# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The XDecomp family as MEMBERS (core/member_abi.mojo): IncrementalPCA
(kind 0), NMF (kind 3), GaussianRandomProjection (kind 5) and
SparseRandomProjection (kind 6) so far; the family's other classes are not
published yet.

Random projections (kinds 5, 6): route `entry` the x_decomp operations
table of the estimator's image (core/decomp_entry_table.mojo, the entry
providers/python/member_xdecomp_boundary_door.mojo `rp_public_*` resolves through `decomp_entries_routed`);
`flags` bit XDECOMP_ROUTE_POOL (a GPU binding with the device pool
operations, the door's `decomp_resident_binding`): the first projection
of a fitted state uploads its matrix once (XD_DEV_ALLOC / XD_DEV_UPLOAD)
and every later one binds that pool id, as the door's resident record does;
freed at refit, import and free (XD_DEV_FREE through the same entry).
The fit reads only X's shape (and a FUSED build scans X there); a transform
is the tiled projection of an X its caller admitted (`tiled` 1), an
inverse_transform the plain product with the pseudo-inverse. No
MEMBER_CAN_TEST_ROWS: the unfused fit never reads X's values
(x_decomp/rp_owner.mojo:91-108 draws from the shape only) and the inverse
product tests nothing (rp_owner.mojo:113-140), so the caller's admission
scans X, as the door's admission does.

MEMBER_OP_NEW parameters, random projections (6):
  [0] kind: 5 Gaussian, 6 Sparse
  [1] n_components: -1 'auto' (johnson_lindenstrauss_min_dim(rows, eps) at
      fit: the door's bound, its two refusals), else the count (> 0)
  [2] eps (read only for 'auto', checked at admission as the bound checks it)
  [3] density: -1 'auto' (1 / sqrt(n_features) at fit), else in (0, 1]
      (Sparse only; 0 for Gaussian)
  [4] compute_inverse_components 0 / 1
  [5] seed: random_state & 0xFFFFFFFF, 0 for None
FastICA (kind 7; the public door providers/python/member_xdecomp_boundary_door.mojo `ica_public_*`,
the same x_decomp table entry): MEMBER_OP_NEW parameters (9):
  [0] kind 7   [1] n_components: -1 None, else the count (min(count, rows,
  features) when whitening; ignored without whitening, as the door)
  [2] whiten: 0 False, 1 'unit-variance', 2 'arbitrary-variance'
  [3] algorithm: 0 'parallel', 1 'deflation'   [4] fun: 0 logcosh, 1 exp, 2 cube
  [5] alpha (fun_args['alpha'], 1.0 by default)   [6] max_iter   [7] tol
  [8] seed: random_state & 0xFFFFFFFF, 0 for None or a given w_init
  [9] a given w_init: the address of the admitted float32 matrix (pinned by
      the plan; 0 none) [10] its rows [11] its columns (lane mf-nbr6; the
      fit refuses a shape other than (nc, nc) in the door's words)
Blocks: 0 scalars float64 [n_components_, n_features_in_, n_iter_, whiten
code, cols (n_features_in_ when whitening, else n_components_), the fit's
fixed-point loop nanoseconds (`fit_loop_`; 0 when imported without it)]; 1
components_ (n_components_ x cols); 2 mixing_ (cols x n_components_); 3
whitening_ (n_components_ x n_features_in_, whitening only); 4 mean_ (1 x
n_features_in_, whitening only). `fit_output = MEMBER_OP_TRANSFORM` writes
the sources (rows x n_components_) into `dst` in the fit call. No
MEMBER_CAN_TEST_ROWS: x_decomp/ica_owner.mojo makes no finite test (the
door's `decomp_input` admission does).

FactorAnalysis (kind 8; the public door providers/python/member_xdecomp_boundary_door.mojo `fa_public_*`,
the same table entry): MEMBER_OP_NEW parameters (6 + noise_variance_init):
  [0] kind 8   [1] n_components: -1 falsy (n_features at fit), else the count
  [2] max_iter   [3] rotation: 0 None, 1 varimax, 2 quartimax   [4] tol
  [5] noise_variance_init: -1 None (ones), else its length c, followed by
      its c values [6 .. 6 + c) (checked against n_features at fit)
FIT option words (lane w749b): [0] svd_method: 0 'lapack' (the exact method), 1 'randomized'; [1] iterated_power
and [2] the seed (random_state's low 32 bits, 0 for None), both read by the randomized method only.
Blocks: 0 scalars float64 [n_components_, n_features_in_, n_iter_, the EM
loop's nanoseconds (`fit_loop_`; 0 after an import), then loglike_ (one word
per EM iteration of a member fit; none after an import)]; 1 components_ (n_components_ x n_features_in_); 2
noise_variance_ (1 x n_features_in_); 3 mean_ (1 x n_features_in_).
Operations: transform (rows x n_components_), score_samples (rows x 1),
score (the mean log-likelihood into `call.value`; no y, no weights);
TRANSFORM with MEMBER_DERIVED reads no X: `call.block` 1 get_covariance, 2
get_precision into `dst` (n_features_in_ x n_features_in_). No
MEMBER_CAN_TEST_ROWS: x_decomp/fa_owner.mojo has no finite test.

Dictionary learning (the typed kit of bindings/dict_learning_run.mojo, the
door's own RUN): DictionaryLearning 9, MiniBatchDictionaryLearning 10,
SparseCoder 11, SparsePCA 12, MiniBatchSparsePCA 13. Route: `entry` the
image's x_decomp operations entry; `flags` XDECOMP_ROUTE_POOL (fitted
operands kept on the device across queries, as the door's resident
record), XDECOMP_ROUTE_KIT_RESIDENT (the kit's `resident`) and the image's
DK_HAS_* bits shifted left by XDECOMP_ROUTE_KIT_SHIFT. Operations: fit
(fit_output TRANSFORM = the door's fit_transform), transform,
inverse_transform. No MEMBER_CAN_TEST_ROWS: the kit borrows X untested
(bindings/decomp_kit_run.mojo:246-252 `borrow`; the door's `decomp_input`
admission tests it, bindings/dict_learning_native_unpack.mojo:127-129).
Coding words of kinds 9, 10, 11 ([1 .. 7], `_coding_words`):
  [1] transform_algorithm 0 lasso_lars, 1 lasso_cd, 2 lars, 3 omp, 4 threshold
  [2] transform_n_nonzero_coefs: NaN None (int(min(max(m / 10, 1), atoms))); a given one as given (wave 4g)
  [3] the lasso / threshold alpha (transform_alpha, else alpha, else 1)
  [4] transform_max_iter (lasso only, else 0)   [5] positive_code (lasso)
  [6] positive_code (threshold)   [7] split_sign 0 / 1
DictionaryLearning (23): [8] n_components (NaN None; any other value as
  given, a negative one included, as the old doors: wave 4g) [9] alpha [10] max_iter
  [11] tol [12] fit_algorithm 0 lars, 1 cd [13] seed (random_state &
  0xFFFFFFFF) [14] positive_dict [15] positive_code [16] transform_max_iter
  [17 .. 19] code_init, [20 .. 22] dict_init (address of the admitted
  float32 matrix pinned by the plan, 0 none; rows; columns: lane mf-nbr6)
MiniBatchDictionaryLearning (23): [8] n_components (as above) [9] batch_size [10] seed
  [11] shuffle [12] max_iter [13] max_no_improvement (-1 None) [14]
  fit_algorithm [15] transform_max_iter [16] positive_dict [17]
  positive_code [18] alpha [19] tol [20 .. 22] dict_init (as above)
SparseCoder (11): [8] the address of the admitted float32 dictionary (the
  admit pins it; the fit copies it into components_, or with
  XDECOMP_CODER_LENT keeps the address as components_) [9] its rows [10] its
  columns
SparsePCA (14): [1] n_components (NaN None, as above) [2] alpha [3] max_iter [4] tol [5] method
  0 lars, 1 cd [6] seed [7] ridge_alpha [8 .. 10] V_init, [11 .. 13] U_init
  (as the dictionary learners' starts)
MiniBatchSparsePCA (11): [1] n_components [2] alpha [3] batch_size [4] seed
  [5] shuffle [6] max_iter [7] max_no_improvement [8] method [9] tol
  [10] ridge_alpha
Blocks: 0 scalars float64 [n_components_, n_features_in_, n_iter_, n_steps_
(0 where the class has none), then error_ (DictionaryLearning, SparsePCA)];
1 components_ (n_components_ x n_features_in_); 2 mean_ (1 x
n_features_in_, SparsePCA kinds only).

Random projection blocks: 0 `MEMBER_BLOCK_SCALARS` float64 [n_components_,
n_features_in_, density_ (0 Gaussian), inverse 0 / 1]; 1
`XDECOMP_BLOCK_COMPONENTS` float32 n_components_ x n_features_in_
(components_); 2 `XDECOMP_BLOCK_RP_INVERSE` float32 n_features_in_ x
n_components_ (inverse_components_; only when the scalars say 1).

One entry, `xdecomp_member_v2`, named by the family's route rows
(decomposition/member_route_rows_fam2e.mojo). It runs
the family's existing typed RUN, the IncrementalPCA native driver
(core/ipca_native_api.mojo `IPCANativeDriver`: IPCA_FIT, IPCA_QUERY,
IPCA_PREPARE, IPCA_FREE) and the NMF native driver (core/nmf_native_api.mojo
`NMFNativeDriver`: NMF_FIT, NMF_INVERSE) over the entry of the `DeviceRoute`
it is handed, the entry the estimator's own door calls
(bindings/ipca_native_door.mojo, bindings/nmf_native_door.mojo). No kernel
is touched. No score (neither class has one).

NMF: route `entry` the x_decomp image's NMF entry; `flags` bit
XDECOMP_ROUTE_NMF_INVERSE (the entry exports the inverse, NMF_CAP_INVERSE;
an inverse_transform without it is refused in the door's words). The fit
with `fit_output = MEMBER_OP_TRANSFORM` writes W into `dst` in the ONE fit
call (the door's fit_transform returns the fit's own W); a transform is the
door's solver run with H fixed (NMF_TRANSFORM), the regularization scaled by
the transform's rows as the door scales it. X is tested finite in the kernel
over its own upload, as the door's deferred admission does.

MEMBER_OP_NEW parameters, NMF (13; word 12 store_history 0 / 1, lane w530-t11b):
  [0] kind: 3 NMF
  [1] n_components: -1 None or 'auto' (n_features at fit), else the count
  [2] init: -1 None (nndsvda when n_components <= min(rows, features), else
      random, at fit), 0 random, 1 nndsvd, 2 nndsvda, 3 nndsvdar, 4 'custom'
      (NMF_INIT_GIVEN, wave 4c: the fit reads W in `call.y`, n x n_components,
      and H in `call.weights`, n_components x features, host float32, as the
      public door admitted them; n_components is H's rows; a pipeline's
      admission still refuses 'custom'); with MEMBER_FIT_OPTIONS (the C
      library's and the Mojo API's fit keywords W and H, lane P3-M-XDEC) the
      two come from the fit's option words instead (`_nmf_custom`)
  [3] solver: 0 'cd', 1 'mu'     [4] beta: 2 frobenius, 1 kullback-leibler, 0 itakura-saito, or any finite number
  [5] max_iter   [6] tol   [7] alpha_W   [8] alpha_H (alpha_W for 'same')
  [9] l1_ratio   [10] shuffle 0 / 1   [11] seed: random_state & 0xFFFFFFFF, 0 for None
  [12] store_history 0 / 1 (the fit keeps `history_`, core/member_history.mojo)
NMF blocks: 0 `MEMBER_BLOCK_SCALARS` float64 [n_components_, n_features_in_,
n_iter_, reconstruction_err_, the solver loop's nanoseconds (fit_loop_; 0
when imported from four words)]; 1 `XDECOMP_BLOCK_COMPONENTS` float32
n_components_ x n_features_in_ (components_); then, only when the fit kept
one, 2 `MEMBER_BLOCK_HISTORY` float64 (cd: sweeps x 1 [violation]; mu: error
tests x 2 [error, iteration]). The same history block, when kept, is the last
saved block of FastICA, LatentDirichletAllocation and MDS (THE FIT HISTORY
below, lane w530-t11b).
NMF calls (wave 4c): `MEMBER_X_FINITE` on FIT / TRANSFORM skips the entry's
finite test (the caller's admission found X finite); a TRANSFORM with
`call.param_count` 13 runs with `call.params` (the caller's current settings,
read per call as the public door reads them) instead of the NEW words.
Dictionary-learning queries (wave 4g, kinds 9 .. 13): a TRANSFORM or
INVERSE_TRANSFORM with `call.param_count` equal to the kind's NEW word count
reads the coding words [1 .. 7] / ridge_alpha from `call.params` (the public
door's per-call read of the transform options); 0: the NEW words, as before.

Route slots read (IncrementalPCA): `entry` the x_decomp image's
IncrementalPCA entry; `flags` bit XDECOMP_ROUTE_RESIDENT (the entry keeps
resident device state, IPCA_CAP_RESIDENT): the fit keeps its device copies
(the door's `keep`), every transform / inverse_transform reads them (the
door's resident owners), a state imported from a fitted estimator prepares
them at its first query (the door's `ipca_owner_operand`). Released at
refit, import and free.

MEMBER_OP_NEW parameters (Float64 words), IncrementalPCA (4):
  [0] kind: 0 IncrementalPCA
  [1] n_components: -1 None, else the count
  [2] whiten: 0 / 1
  [3] batch_size: -1 None (5 * n_features at fit, as the door), else the size

Views: X dense row-major host float32, admitted finite by the caller's
UNPACK as the door's admission does; no y (ignored), no sample weights
(refused), no row or column index, no device-home view.
`call.fit_output = MEMBER_OP_TRANSFORM` writes the training rows'
projection to `dst` (rows x n_components_) in the fit call; with
n_components None the width is known after the fit (min(rows, features)):
the caller sizes `dst` from OUTPUTS or passes the count.

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), IncrementalPCA,
in index order:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_components_, n_features_in_,
    n_samples_seen_, noise_variance_, batch_size_]
  1 `XDECOMP_BLOCK_COMPONENTS` (MEMBER_BLOCK_FAMILY) float32 n_components_ x n_features_in_
  2 `XDECOMP_BLOCK_SINGULAR` 1 x n_components_   (singular_values_)
  3 `XDECOMP_BLOCK_MEAN` 1 x n_features_in_       (mean_)
  4 `XDECOMP_BLOCK_VAR` 1 x n_features_in_        (var_)
  5 `XDECOMP_BLOCK_VARIANCE` 1 x n_components_   (explained_variance_)
  6 `XDECOMP_BLOCK_RATIO` 1 x n_components_      (explained_variance_ratio_)
An import needs every block.

Isomap (kind 16) and LocallyLinearEmbedding (kind 17) run the manifold kit
(bindings/mani_kit_run.mojo `MRun`), one image from the route: `entry` the
x_decomp table of the estimator's binding. NEW words:
  both [0] kind, [1] the image's x_decomp capability word, [2] the ordered-LLE
    word (0 / 1: fast mode on Metal), [3] the binding key its pool ids carry
  Isomap [4] n_neighbors (-1 a radius model), [5] metric code,
    [6] Minkowski power, [7] eigen_solver (0 dense, 1 auto, 2 arpack), [8] n_components,
    [9] a radius model (0 / 1), [10] the radius (float32-rounded), [11] the
    byte count of the radius text (`str(radius)`), its UTF-8 bytes from
    word [12] (lane mf-nbr6)
  LLE [4] method (0 standard, 1 ltsa, 2 hessian, 3 modified), [5] n_neighbors,
    [6] n_components, [7] reg, [8] hessian_tol ([16] modified_tol), [9] eigen_solver
    (0 dense, 1 auto, 2 arpack), [10] max_iter, [11] the Philox seed word, [12] the
    helper (default-mode) image's capability word (-1: the route's own image),
    [13] its ordered-LLE word, [14] its key; its entry is `route.second`
Operations: fit (fit_output TRANSFORM = embedding_), transform of new rows.
MDS (kind 18, lane mf-member8; fit, export and import: the class has no
transform) runs the same kit: words [1 .. 3] as above, then
[4] metric code, [5] Minkowski power, [6] metric_mds (0 / 1), [7] the
normalized-stress word (the door's `_norm`), [8] n_components, [9] init
(MDS_INIT_CLASSICAL / MDS_INIT_RANDOM; an array init is a fit argument lent
in `call.y` with XDECOMP_MDS_INIT_LENT, wave 4h), [10] n_init, [11] the Philox seed word, [12] max_iter,
[13] eps (bindings/mani_decomp_native_door.mojo `_mds_fit`'s plan). Its
matrices: dissimilarity_matrix_, embedding_; scalars [n, n_features_in_,
n_components, stress_, then (rows, cols) per matrix, then n_iter_].
ClassicalMDS (kind 19, lane typed-core-L5 wave 5; fit, export and import: the
class has no transform) runs the same kit: words [1 .. 3] as above, then [4]
metric code, [5] Minkowski power, [6] n_components
(bindings/mani_decomp_native_door.mojo `_cmds_fit`'s reads, moved: `cmds_core`).
Its matrices: dissimilarity_matrix_, eigenvalues_ (1 x n_components),
embedding_; scalars [n, n_features_in_, n_components, 0, then (rows, cols) per
matrix].
Blocks: 0 scalars float64 [n, n_features_in_, n_components, Isomap
n_connected_components_ / LLE reconstruction_error_, then (rows, cols) of
every matrix], then float32 matrices: Isomap dist_matrix_m_, _k_col, _k_all,
eigenvalues_m_, eigenvectors_m_, embedding_m_, _Kc, _iso_v_m_, _fit_X; LLE
embedding_m_, _fit_X. The state owns them (no pointer into a fit buffer).

The fitted state is OWNED here, in a process-wide store of fixed chunks
(the linear member's store): a slot never moves once minted, the lock covers
only mint, free and the handle lookup; resident handles are released after
the lock. Serial by nature here: the store's bookkeeping; the kernels are
the family's.
"""
from core.abi.abi_reads import MEMBER_READS_INVERSE
from std.memory import unsafe_memcpy
from core.member_schema_text import schema_float_repr
from x_decomp.ipca_native_api import (
    IPCANativeDriver, IPCAFitRequest, IPCAQueryRequest, IPCAOutputs, IPCAStateIds, IPCAPartialRequest, IPCAPrevious,
)
# lane w530-t16: IncrementalPCA's get_covariance / get_precision run PCA's factor-model query (TSVD_PCA_FACTOR) on the
# decomposition provider the IncrementalPCA route carries in `second` (decomposition/member_route_rows_fam2e.mojo)
from x_decomp.tsvd_native_api import TSVDFitRequest, TSVDNativeDriver, TSVD_PCA_FACTOR
from x_decomp.pca_native_api import PCAFoldStore
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_OUTPUTS,
    MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_PARTIAL_FIT,
    MEMBER_OP_SCORE, MEMBER_OP_SCORE_SAMPLES, MEMBER_CAN_SCORE, MEMBER_CAN_SCORE_SAMPLES, MEMBER_OP_PREDICT,
    MEMBER_OP_DECISION, MEMBER_CAN_PREDICT, MEMBER_CAN_DECISION, MEMBER_CAN_FIT, MEMBER_CAN_TRANSFORM,
    MEMBER_CAN_INVERSE_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_core import MEMBER_IGNORES_Y, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_TRANSFORM  # lane w925: `_rows_bits`
from core.abi.abi_residency import MEMBER_DEVICE_X_STEP
# `_rows_bits`
from core.abi.abi_residency import MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_DST_TRANSFORM
from core.abi.abi_fit_output import MEMBER_FIT_OUTPUT_SLOT
from core.io.io_enter import MemberHandoffSaved, member_handoff_enter
from core.io.io_core import (
    member_handoff_finite, member_handoff_route, member_handoff_write_view, member_is_handoff, member_word_view,
)
from core.member_handed_dst import MemberHandedDst, MemberMadeSlot
from core.member_predict_dst import MemberLeft, member_call_at
from core.fold_x_word import fold_x_slot  # lane w1433: `_mcd_labels`, with the four names below
from core.abi.abi_residency import MEMBER_DEVICE_DST_CODES
from core.io.io_core import member_handoff_new, member_x_word
from core.prep_entry_table import xp_transport_call
from core.xp_dev_codes import XP_DEV_LABELS
from core.abi.abi_archive import MEMBER_IMPORT_SET  # lane w14-core item 2: `_assigned`
from core.abi.abi_core import MEMBER_GIL_FREE
from core.abi.abi_given import MEMBER_ROWS_TOGETHER
from core.member_dtypes import MEMBER_U8  # audit w743a: BernoulliRBM gibbs' booleans
from core.abi.abi_core import MEMBER_X_UNTESTED
from core.abi.abi_sparse import MEMBER_X_FROM_SPARSE
from core.abi.abi_calls import MEMBER_DERIVED
from core.abi.abi_finite import MEMBER_X_FINITE
from core.abi.abi_finite import MEMBER_STATE_UNTESTED
from core.abi.abi_core import MEMBER_HOME_DEVICE, MEMBER_FIT_OPTIONS, MEMBER_FAMILY_QUERY
from core.host_finite_scan import host_all_finite_f32_strided
# lane w520-s3a: error_norm's one body (the covariance members'), an x_prep program on the transport the
# MinCovDet / EllipticEnvelope route carries in `second` (decomposition/member_route_rows_fam2e.mojo)
from covariance.words import cov_error_norm_run, COV_NORM_FROBENIUS, COV_NORM_SPECTRAL
from x_prep.prep_classify_prog_run import ClsRunPlan
from naive_bayes.nb_route_rows import (
    naive_bayes_route_image_flags, NB_ROUTE_OUT, NB_ROUTE_SCRATCH, NB_ROUTE_RANGES, NB_ROUTE_DEV_STORE,
    NB_ROUTE_TAKE_ROWS,
)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from neighbors.handed_slot import HandedSlot  # lane w997: a tree's neighbours left on the device for the kit
from core.seq_member_rows import SeqRows, member_rows_open, seq_rows_close, seq_rows_route, seq_rows_count
from x_decomp.nmf_native_api import (
    NMFNativeDriver, NMFFitRequest, NMFInverseRequest, NMFBatchRequest, nmf_regularization,
)
from core.admitted_refusals import admitted_finite_refuse, admitted_finite_wording
from x_decomp.rp_native_run import (
    rp_density, rp_density_ok, rp_fit_fused_ok, rp_check_features, rp_project_tiled, RP_PROJECT_PINV,
)
from x_decomp.decomp_factor_api import (
    RPFitRequest, RPProjectRequest, rp_fit_call, rp_project_call,
    ICAFitRequest, ICAProjectRequest, ica_fit_call, ica_project_call,
    FAFitRequest, FAQueryRequest, fa_fit_call, fa_query_call,
    LDARequest, lda_call, LDA_REFUSAL_FIT, LDA_REFUSAL_TRANSFORM, LDA_REFUSAL_PARTIAL_FIT,
)
from x_decomp.descriptor_schema import XD_DEV_ALLOC, XD_DEV_DOWNLOAD, XD_DEV_FREE, XD_DEV_UPLOAD
from x_decomp.jl_run import jl_bound
from x_decomp.ipca_run import ipca_batch_size, ipca_check_features, ipca_check_inverse, ipca_reads_previous
from x_decomp.fa_native_run import (
    fa_fit_plan, fa_check_count, fa_psi_word, fa_check_noise_init, fa_fit_refuse, fa_check_width,
)
from x_decomp.nmf import NmfArgs
from core.abi.abi_core import MEMBER_BLOCK_HISTORY
# audit w736a: NMF's
from core.abi.abi_core import MEMBER_BLOCK_NOTICES, MEMBER_CAN_NOTICES
from core.abi.abi_fit_output import MEMBER_FIT_OUTPUT_HELD
from core.member_notices import member_notice_add, MEMBER_NOTICE_WORDS
from core.member_notice_code_max_iter import MEMBER_NOTICE_MAX_ITER_REACHED  # a leaf
from core.member_notice_code_nmf_nndsvd import MEMBER_NOTICE_NMF_NNDSVD_ZEROS  # a leaf
from core.member_notice_code_ica_small import MEMBER_NOTICE_ICA_SMALL_VALUES  # a leaf
from core.member_notice_code_mcd_rank import MEMBER_NOTICE_MCD_RANK  # a leaf
from core.member_notice_code_mcd_rose import MEMBER_NOTICE_MCD_ROSE  # a leaf
from core.sparse_result import dense_f32_result, dense_f32_result_take
from core.fit_history import FitHistory
from core.member_history import history_asked, history_export, history_import, history_walk_count
from core.member_history import fit_option  # lane w749b: FactorAnalysis' svd_method, iterated_power, random_state
# lane w749b: Isomap's and LocallyLinearEmbedding's neighbors_algorithm='kd_tree' / 'ball_tree' through the one
# neighbour-search entry
from cluster.neighbor_words import (
    NEIGHBOR_ALGORITHM_BALL_TREE, NEIGHBOR_ALGORITHM_KD_TREE, NEIGHBOR_CODE_MOVED, neighbor_pairwise_code,
    neighbor_tree_admit,
)
# audit w1050a: Isomap's metric_params with a ball tree, a map of the rows
from neighbors.metric_space import (
    MSPACE_FORM_COV, MSPACE_FORM_VI, metric_space_build, metric_space_inverse, metric_space_take_list,
)
from cluster.seam_neighbor_tree import seam_neighbor_tree, seam_neighbor_tree_drop
from cluster.tree_state import NEIGHBOR_EXEC_COLUMN, NEIGHBOR_EXEC_KEPT, StateTree  # lane w997: the tree a state holds
from core.host_finite_scan import host_all_finite_f32
from neighbors.impl.distance.detail.distance_ops import DIST_L1, DIST_L2_SQRT_EXPANDED, DIST_LINF, DIST_LP_UNEXPANDED
# lane w1050: Isomap, MDS and ClassicalMDS by the metrics of pairwise_distances the kit has no kernel for
from core.pairwise_ask import (
    PAIRWISE_METRIC_BASE, PAIRWISE_TAIL_HEAD, pairwise_ask_of_words, pairwise_tail_words,
)
from neighbors.impl.distance.detail.distance_cells import (
    PD_HAVERSINE, PD_NAN_EUCLIDEAN, PD_PRECOMPUTED, pd_metric_name,
)
from spatial.seam_pairwise import seam_pairwise_between, seam_pairwise_rows
from x_decomp.nmf_words import NMF_INIT_NNDSVD, NMF_INIT_NNDSVDAR, NMF_INIT_GIVEN, NMF_TRANSFORM  # the leaf (split-stack-linalg)
from x_decomp.nmf_batch_words import (  # a leaf, as nmf_words
    NMF_BATCH_FIT, NMF_BATCH_FIRST, NMF_BATCH_NEXT, NMF_BATCH_SOLVE, NmfBatchArgs,
)
from x_decomp.nmf_native_run import nmf_components, nmf_fit_init, nmf_fit_request, nmf_check_features, nmf_check_custom
from x_decomp.nmf_native_run import nmf_batch_rho, nmf_batch_check_features
from x_decomp.decomp_owner_common_run import decomp_gemm_check, decomp_min_samples
from core.entry_table import EntryRef, entry_ref_call, entry_ref_unresolved
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import shared_slot_lock, shared_slot_unlock
from core.member_store import MemberStore, MEMBER_STORE_GONE
from x_decomp.decomp_kit_run import DKit, DK_SCALE, DK_ADDS
from x_decomp.rbm_run import (  # lane w743: BernoulliRBM
    RbmModel, rbm_gibbs, rbm_gibbs_words, rbm_hidden, rbm_pseudo_likelihood, rbm_start, rbm_train,
)
from x_decomp.mcd_run import McdFit, mcd_fit_run, mcd_labels_run, mcd_mahal, mcd_raw_groups_run, mcd_score_run
from x_decomp.mcd_run import mcd_correct, mcd_reweight  # lane w1107
from x_decomp.als_run import (
    AlsFitWords, AlsTop, als_first_rows, als_fit_run, als_recommend_run, als_unit_run, als_similar_run, als_row_check,
    als_recommend_skip_row, als_count_refused, als_id_check, als_filter_row, als_recommend_rows_run,
    als_similar_rows_run,
)
from core.member_csr_input import member_csr_given
from recsys.seam_als import seam_als_listed  # lane w1422: a sparse user_items and ratings
from core.member_lent import (
    MEMBER_LENT_GIVEN, member_matrix_slots, member_matrix_take_f32, member_tail_address, member_tail_count,
    member_tail_slots,
)
from core.fit_loop_clock import FitLoop
from core.member_dtypes import MEMBER_I64
from x_decomp.decomp_native_impl import decomp_f32_to_i32
from x_decomp.mani_kit_run import F32_INDEX_MAX, MRun, MImage, MFitted, SEL_MIN
from core.cluster_member_words import member_words_byte_slots, member_words_take_text
from core.cluster_member_words import member_words_f32_slots, member_words_take_f32
from x_decomp.mani_decomp_run import (
    IsoPlan, IsoState, iso_fit_run, iso_transform_run, LlePlan, lle_fit_run, lle_transform_run, LLE_HESSIAN,
    LLE_MODIFIED, MdsPlan, mds_dissimilarity_run, mds_fit_run, MDS_INIT_ARRAY, iso_reconstruction_error_run,
    cmds_core, MANI_METRIC_PRECOMPUTED, mani_missing_far, mani_refuse_asymmetric,
)
from x_decomp.dict_learning_run import (
    EncodeWords, Gram, DictWords, MiniBatchWords, SpcaFit, dl_split_sign, dl_encode_run, dl_inverse_run,
    dl_dict_learning, dl_minibatch_fit_stats, dl_minibatch_partial, dl_minibatch_start, dl_spca_project, dl_spca_inverse, dl_spca_fit_run,
    dl_encode_budget, dl_needs_gram, dl_fit_components, dl_fit_split, dl_batch_plan, dl_minibatch_iters,
    dl_coder_check_width,
)

comptime XDECOMP_KIND_IPCA = 0
comptime XDECOMP_IPCA_PARAM_COUNT = 4
comptime XDECOMP_KIND_NMF = 3
comptime XDECOMP_NMF_PARAM_COUNT = 13  # word 12: store_history (lane w530-t11b)
comptime XDECOMP_KIND_GRP = 5
comptime XDECOMP_KIND_SRP = 6
comptime XDECOMP_RP_PARAM_COUNT = 6
comptime XDECOMP_KIND_ICA = 7
comptime XDECOMP_ICA_PARAM_COUNT = 12   # [9 .. 11] a given w_init (lane mf-nbr6)
comptime XDECOMP_KIND_FA = 8
comptime XDECOMP_FA_PARAM_COUNT = 6  # plus the noise_variance_init values
# The dictionary-learning kinds run the typed kit (core/decomp_kit_run.mojo
# `DKit` over the image's x_decomp operations entry).
comptime XDECOMP_KIND_DL = 9
comptime XDECOMP_DL_PARAM_COUNT = 23    # [17 .. 22] code_init, dict_init (lane mf-nbr6)
comptime XDECOMP_DL_INIT_WORD = 17
comptime XDECOMP_KIND_MBDL = 10
comptime XDECOMP_MBDL_PARAM_COUNT = 23  # [20 .. 22] dict_init (lane mf-nbr6)
comptime XDECOMP_MBDL_INIT_WORD = 20
comptime XDECOMP_KIND_CODER = 11
comptime XDECOMP_CODER_PARAM_COUNT = 11
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_TRANSFORM / MEMBER_OP_INVERSE_TRANSFORM of a SparseCoder state (kind 11;
#: lane typed-core-L5, wave 4h; the flag word's 2^32, family-local, noted in core/member_abi.mojo). FIT: the
#: dictionary at NEW word [8] (words [9] x [10]) is LENT: the state keeps that address as its components_ and copies
#: nothing; the caller's held owner pins the admitted dictionary for the state's whole life (an in-place edit of it
#: is read by the next query); X is not read (the caller made SparseCoder's width check). A query: the dictionary of
#: THIS call is lent in `call.y` (atoms x n_features, dense host F32), borrowed for the call only and read in place,
#: its Gram per call (the old door's per-call admission of a dictionary it could not keep). 0 (the default): FIT
#: copies the dictionary into components_; a query reads the state's components_ (device copy and Gram kept).
comptime XDECOMP_CODER_LENT = 4294967296
comptime XDECOMP_KIND_SPCA = 12
comptime XDECOMP_SPCA_PARAM_COUNT = 14  # [8 .. 13] V_init, U_init (lane mf-nbr6)
comptime XDECOMP_SPCA_INIT_WORD = 8
comptime XDECOMP_KIND_MBSPCA = 13
comptime XDECOMP_MBSPCA_PARAM_COUNT = 11
comptime XDECOMP_KIND_ENVELOPE = 14
comptime XDECOMP_ENVELOPE_PARAM_COUNT = 6
#: `call.flags` of a MinCovDet / EllipticEnvelope (kind 14) MEMBER_OP_FIT (lane typed-core-L5, wave 5; family-local
#: in this member, noted in core/member_abi.mojo), default off: NEW word [1] is the support size h itself, as the
#: public door computed it (core/mcd_run.mojo `mcd_support_size`, with Python's `int(fraction * n)` where RUN
#: cannot give its answer), not the support fraction.
comptime XDECOMP_MCD_SUPPORT_GIVEN = 4503599627370496   # 2^52
#: `call.flags` of a kind-14 MEMBER_OP_SCORE_SAMPLES (wave 5; family-local), default off: `mahalanobis(X)`, the
#: squared Mahalanobis distances themselves (the door's MCD_OPN_MAHALANOBIS: not negated), on a MinCovDet state too.
#: Kind 14 also answers (wave 5, default off for every existing caller, no capability bit changed): MEMBER_OP_SCORE
#: on a MinCovDet state (contamination word 0: `MinCovDet.score`, the door's `mcd_score_run`, into `call.value`), and
#: on an EllipticEnvelope state with this flag (the public door's MCD_OPN_SCORE: `MinCovDet.score(envelope, X)`,
#: which the old door answered with the same `mcd_score_run` for either class; audit lane A5, wave 5);
#: TRANSFORM with MEMBER_DERIVED block 1 (`get_precision`: the fitted _precision into `dst`, p x p); a query whose
#: `call.params` holds one word takes it as offset_ (the public door reads offset_ per call, as the old door did);
#: MEMBER_STATE_UNTESTED re-tests location_ / _precision finite where the old door admitted them per call.
comptime XDECOMP_MCD_MAHALANOBIS = 9007199254740992   # 2^53
comptime XDECOMP_KIND_LDA = 15
#: word 15: store_history 0 / 1 (lane w530-t11b; a NEW word, not a fit option: a constructor fit option rides every
#: PARTIAL_FIT too, whose call words this kind reads by count)
comptime XDECOMP_LDA_PARAM_COUNT = 16
#: LatentDirichletAllocation THE CALL'S WORDS (lane typed-core-L5, wave 5; default off: `param_count` 0 keeps every
#: existing caller on the state's NEW words and fitted scalars). A MEMBER_OP_TRANSFORM / MEMBER_OP_SCORE whose
#: `call.params` holds these `XDECOMP_LDA_CALL_WORDS` words runs with them, as the public door read them from the
#: estimator on every call (bindings/lda_native_door.mojo `_run`, recoverable at the parent of the switch commit):
#: [0] kind, [1] unused, [2] doc_topic_prior_, [3] topic_word_prior_, [4] [5] unused, [6] max_iter,
#: [7] max_doc_update_iter, [8] the seed (`_seed`), [9] evaluate_every, [10] learning_offset, [11] learning_decay,
#: [12] mean_change_tol, [13] total_samples, [14] perp_tol, [15] `_draw`, [16] `n_batch_iter_`, [17] the flag
#: (transform: normalize; perplexity: sub_sampling). With MEMBER_STATE_UNTESTED (on TRANSFORM, SCORE and
#: PARTIAL_FIT of this kind) the state's two blocks are re-tested finite first (`_lda_retest`: the old door's
#: per-call admission of components_ and exp_dirichlet_component_, which the public door publishes as views).
comptime XDECOMP_LDA_CALL_WORDS = 18
#: A LatentDirichletAllocation MEMBER_OP_PARTIAL_FIT (wave 5; the kind refused the operation before) takes these
#: words: the call's words above with [1] n_components (read by the first batch), [5] batch_size, [17] 1 for the
#: first batch (no fitted state: `fresh`), [18] the PREVIOUS state's handle (0 for the first batch; read only, as
#: the old door read the public components_ / exp_dirichlet_component_, which the public door publishes as that
#: state's views). The batch is fitted into THIS (new) state.
comptime XDECOMP_LDA_PARTIAL_WORDS = 19
#: `call.flags` of a LatentDirichletAllocation MEMBER_OP_SCORE (wave 5; family-local in this member, noted in
#: core/member_abi.mojo), default off: `perplexity(X, sub_sampling)` (the door's LDA op 4: the same LDARequest,
#: its value in `call.value`) in place of the approximate bound `score(X)`.
comptime XDECOMP_LDA_PERPLEXITY = 2251799813685248   # 2^51
comptime XDECOMP_KIND_ISOMAP = 16
comptime XDECOMP_ISOMAP_PARAM_COUNT = 13  # plus the radius text's byte words (lane mf-nbr6)
#: lane w749b: Isomap's neighbors_algorithm (0 'auto' and 'brute': the fit's own search over the pairwise distances;
#: 2 'kd_tree', 3 'ball_tree': the neighbours of that tree, cluster/neighbor_search.mojo), the word before the text
comptime XDECOMP_ISOMAP_ALGORITHM_WORD = 12
#: the FIT option words of tol and max_iter (0: None) of the Lanczos iteration: Isomap's [0] [1],
#: LocallyLinearEmbedding's tol [0] (its max_iter is word 10)
comptime _MANI_FIT_OPTION_TOL = 0
comptime _MANI_FIT_OPTION_MAX_ITER = 1
comptime XDECOMP_KIND_LLE = 17
comptime XDECOMP_LLE_PARAM_COUNT = 17    # [12 .. 14] the helper image (lane mf-nbr6); [15] neighbors_algorithm; [16]
comptime XDECOMP_LLE_HELPER_WORD = 12
#: lane w812: modified_tol, a word of its own. It shared word 8 with hessian_tol, and a parameter that a method does
#: not read packs its default: method='hessian' ran at modified_tol's 1e-12 and divided by a sum that is 0 to rounding
comptime XDECOMP_LLE_MODIFIED_TOL_WORD = 16
#: lane w749b: LocallyLinearEmbedding's neighbors_algorithm, Isomap's codes
comptime XDECOMP_LLE_ALGORITHM_WORD = 15
comptime XDECOMP_KIND_MDS = 18           # lane mf-member8
comptime XDECOMP_MDS_PARAM_COUNT = 15  # word 14: store_history (lane w530-t11b; the fit's option words hold init)
comptime XDECOMP_KIND_CMDS = 19          # lane typed-core-L5, wave 5 (ClassicalMDS: its door's `_cmds_fit`, moved)
comptime XDECOMP_CMDS_PARAM_COUNT = 7
#: AlternatingLeastSquares (audit lane A5, wave 5 second run): bindings/als_native_door.mojo `als_fit` / `als_query`
#: (recoverable at the parent of the switch commit) moved, the same core/als_run.mojo steps over the same kit.
#: NEW words: [1] unit confidence (alpha == 1.0, the door's Python compare), [2] alpha, [3] the seed word (masked to
#: 32 bits), [4] factors, [5] use_cg, [6] cg_steps, [7] iterations, [8] calculate_training_loss, [9] regularization,
#: [10] feedback (1 explicit).
#: FIT: X = user_items (float32 users x items; a sparse descriptor and ratings: `_fit_als_listed`). Blocks: scalars [n_users, n_items, the user width,
#: iterations, the sweep loop's nanoseconds, the item width, then the recorded losses], user_factors, item_factors
#: (an IMPORT may hold item_factors alone: n_users 0, `_ALS_HEAD`). Handles: the two factors'
#: device copies (uploaded at the first query of a resident route, kept, as the door's resident record kept them)
#: and [2] the unit-normalised item factors (similar_items, kept the same way).
#: PREDICT: recommend / similar_items with THE CALL'S WORDS in `call.params` (XDECOMP_ALS_QUERY_WORDS: [0] 0
#: recommend / 1 similar_items, [1] the user or item id, [2] N, [3] 1 when recommend filters the liked items of
#: `call.y`, the admitted user_items) and THE DESTINATION AS A TABLE OF STORE ADDRESSES: `call.dst.data` holds three
#: host Int words (MEMBER_I64 1 x 3) [the ids int32 store, the scores float32 store, their capacity
#: min(N, n_items)]; each of the c results is written ONCE from the per-call kit into its final store, as the door's
#: `_topn_pack` wrote its two arrays; c comes back in `call.out_cols`. MEMBER_STATE_UNTESTED re-tests the factors
#: the call reads where the door admitted them (not a kept device copy: the door's resident hit).
comptime XDECOMP_KIND_ALS = 20
comptime XDECOMP_ALS_PARAM_COUNT = 11
#: MiniBatchNMF (lane w736). NEW words [1] .. [12] are NMF's ([3] 1: the multiplicative update; [10], [12] 0), then
#: [13] batch_size, [14] max_no_improvement (0 None), [15] forget_factor, [16] fresh_restarts 0 / 1,
#: [17] fresh_restarts_max_iter, [18] transform_max_iter (0 None: max_iter). Operations: fit (fit_output TRANSFORM
#: its W), partial_fit, transform, inverse_transform; blocks: `_export_nmf_batch`.
comptime XDECOMP_KIND_MBNMF = 21
comptime XDECOMP_MBNMF_PARAM_COUNT = 19
#: BernoulliRBM (lane w743; x_decomp/rbm_run.mojo). NEW words: [1] n_components, [2] learning_rate, [3] batch_size,
#: [4] n_iter, [5] random_state's low 32 bits. Operations: fit (fit_output TRANSFORM the hidden probabilities),
#: partial_fit, transform, score_samples and PREDICT's query XDECOMP_RBM_QUERY_GIBBS (gibbs). Blocks: the scalars
#: [n_components, n_features_in_, the steps taken, batch_size], components_, intercept_hidden_, intercept_visible_,
#: h_samples_ (batch_size x n_components). The steps taken number the draws: a step of partial_fit and a gibbs call
#: each take the next one, so a repeated gibbs draws anew, as scikit-learn's held random_state_ does.
comptime XDECOMP_KIND_RBM = 22
comptime XDECOMP_RBM_PARAM_COUNT = 6
comptime XDECOMP_RBM_QUERY_GIBBS = 1
comptime _RBM_BLOCKS = 4
#: [4] the address of the filter_items skip row (x_decomp/als_run.mojo `als_filter_row`, 1 x n_items float32), 0 none.
comptime XDECOMP_ALS_QUERY_WORDS = 5
#: `call.flags` of MEMBER_OP_FIT to an MDS state (kind 18; lane typed-core-L5, wave 4h; the flag word's 2^33,
#: family-local, noted in core/member_abi.mojo): the caller's UNPACK admitted the `init` array of `MDS.fit(X,
#: init=...)` as the public door does (`admit_family_meta(init, 2, "init")`, float32 C order, its pin held through
#: the call) and lends it in `call.y` (rows x cols, dense host F32), borrowed for the fit only and read by
#: mds_fit_run's start snapshot exactly as the door passed it (MDS_INIT_ARRAY, ndim 2): no copy into the words;
#: NEW word [9] is then not read. 0 (the default): the start is NEW word [9] (classical_mds or random).
comptime XDECOMP_MDS_INIT_LENT = 8589934592
#: `call.flags` of an Isomap MEMBER_OP_TRANSFORM (lane typed-core-L5, wave 4i; family-local, noted in
#: core/member_abi.mojo), default off: `Isomap.reconstruction_error()` (bindings/mani_decomp_native_door.mojo
#: `_iso_reconstruction_error`, recoverable at the parent of the switch commit): the same
#: `iso_reconstruction_error_run` over the state's _Kc and eigenvalues_m_ blocks on the same image, X unread, the
#: error written as one Float64 at `call.dst.data`. Without it a transform is a transform, as before.
comptime XDECOMP_ISO_RECON = 72057594037927936   # 2^56
#: `call.flags` of MEMBER_OP_EXPORT (audit lane AMISC, wave 6; family-local, every kind), default off: export
#: nothing, release this state's device copies (`_release`: the pool handles, the Gram, the IPCA / ALS device
#: state) and leave the state fitted on its host words; a later query re-uploads. A refit sends it to the state
#: its model holds before the new state allocates, as the old doors dropped the model's resident record before
#: the fit (bindings/decomp_kit_native_door.mojo `decomp_resident_drop` at f2ed0dbf1e): the device holds no old
#: copy beside the new fit's buffers, and a refit that fails leaves the model fitted, as before. A call still
#: running on that state (another thread) keeps the copies until it ends, then they go (`_release_or_owe` /
#: `_unpin`, lane FZ: the old record entry it held kept its buffer alive the same way).
comptime XDECOMP_DEVICE_RELEASE = 140737488355328   # 2^47 (family-local; was 2^59, a shared value: lane FZ)
#: `call.flags` of MEMBER_OP_EXPORT of an Isomap / LocallyLinearEmbedding fitted matrix (audit round 1, D1;
#: family-local), default off: a matrix the state holds on the device only is answered as its pool id (`dst.data`
#: the id, `dst.home` MEMBER_HOME_DEVICE), NOT downloaded, so the public `_ManifoldMatrix` owner can be a view of
#: it, as the old fit's `mk_owner` handed the owner that pool id with no download. A host matrix answers its words.
comptime XDECOMP_MANI_EXPORT_DEVICE = 281474976710656   # 2^48
#: An IncrementalPCA MEMBER_OP_PARTIAL_FIT (lane typed-core-L5, wave 4i; no flag: the kind refused the operation
#: before) takes `call.params` = these three words: [0] n_components (-1: None), [1] n_samples_seen before this
#: batch, [2] the PREVIOUS state's handle (0: none; read when n_samples_seen > 0, as the old door read the public
#: components_ / singular_values_ / mean_ / var_, which the public door publishes as that state's views). The
#: batch is fitted into THIS (new) state; the previous state is read only (its resident copies lent as ids).
comptime XDECOMP_IPCA_PARTIAL_WORDS = 3

comptime XDECOMP_BLOCK_COMPONENTS = MEMBER_BLOCK_FAMILY
comptime XDECOMP_BLOCK_SINGULAR = MEMBER_BLOCK_FAMILY + 1
# Random projections: the pseudo-inverse in the second family block.
comptime XDECOMP_BLOCK_RP_INVERSE = MEMBER_BLOCK_FAMILY + 1
comptime XDECOMP_BLOCK_MEAN = MEMBER_BLOCK_FAMILY + 2
comptime XDECOMP_BLOCK_VAR = MEMBER_BLOCK_FAMILY + 3
comptime XDECOMP_BLOCK_VARIANCE = MEMBER_BLOCK_FAMILY + 4
comptime XDECOMP_BLOCK_RATIO = MEMBER_BLOCK_FAMILY + 5
#: `fit_loop_` (lane P3-M-XDEC, 2026-12-06; C_LIBRARY_PASS3_SPEC.md 2.3): EXPORT by name only, float64 1 x 2
#: (iterations, milliseconds), the pair the Python door packs at fit (bindings/member_xdecomp_boundary_door.mojo
#: `FitLoop(iterations, loop_ns, True)` -> (iterations, milliseconds())) from the scalars' iteration and nanosecond
#: words of NMF (2, 4), FastICA (2, 5), FactorAnalysis (2, 3) and AlternatingLeastSquares (3, 4). Refused after an
#: import (no loop ran). The same number as the sequence member's (sequence/fit_loop_words.mojo pattern, lane
#: cfix-g); family-local, never an index block (a save and the digest do not read it).
comptime XDECOMP_BLOCK_FIT_LOOP = MEMBER_BLOCK_FAMILY + 4097
#: AlternatingLeastSquares `training_loss_` (lane P3-M-XDEC): EXPORT by name only, float64 1 x k, the losses the
#: fit recorded after its six head scalars (`_ALS_HEAD`), as the Python door publishes them; refused in Python's
#: words when the fit recorded none (calculate_training_loss=False: the Python object has no such attribute).
comptime XDECOMP_BLOCK_ALS_LOSS = MEMBER_BLOCK_FAMILY + 4098
#: AlternatingLeastSquares recommend / similar_items as schema RESULT methods (lane AUDIT-P3-M-XDEC): the top-N ids
#: (int32, 1 x c) and scores (float32, 1 x c) the last `_query_als_result` kept, EXPORT by name only (the result's two
#: outputs, read right after the call: core/member_host_door.mojo `member_host_call`); never an index block.
comptime XDECOMP_BLOCK_ALS_IDS = MEMBER_BLOCK_FAMILY + 4099
comptime XDECOMP_BLOCK_ALS_SCORES = MEMBER_BLOCK_FAMILY + 4100
#: MiniBatchNMF `n_iter_` and `reconstruction_err_` (audit w736a): EXPORT by name only, float64 1 x 1, a view of the
#: scalars' word 2 or 3; refused in Python's words while no fit gave one (after partial_fit alone, as scikit-learn's
#: object has neither attribute then).
comptime XDECOMP_BLOCK_MBNMF_PASSES = MEMBER_BLOCK_FAMILY + 4101
comptime XDECOMP_BLOCK_MBNMF_ERROR = MEMBER_BLOCK_FAMILY + 4102
#: BernoulliRBM gibbs' answer (audit w743a): EXPORT by name only, the last call's visible rows, rows x n_features_in_
#: bytes 0 or 1 (MEMBER_U8, scikit-learn's boolean array).
comptime XDECOMP_BLOCK_RBM_DRAWN = MEMBER_BLOCK_FAMILY + 4103
#: Isomap and LocallyLinearEmbedding `execution_` (audit w997a): EXPORT by name only, a view of the state's
#: NEIGHBOR_EXEC_KEPT int32 words about its last neighbour search (cluster/tree_state.mojo StateTree.report); refused in
#: Python's words while no search has run (a loaded model before its first transform). Never an index block: a save and
#: the digest do not read it.
comptime XDECOMP_BLOCK_EXECUTION = MEMBER_BLOCK_FAMILY + 4104
#: MinCovDet / EllipticEnvelope reweight_covariance's covariance (lane w1107): EXPORT by name only, before its consistency
#: factor; its support mask is XDECOMP_BLOCK_RBM_DRAWN's bytes, one a row. Never an index block.
comptime XDECOMP_BLOCK_ALS_SUM = MEMBER_BLOCK_FAMILY + 4106  # explain's total_score (float32, 1 x 1)
comptime XDECOMP_BLOCK_MCD_REWEIGHTED = MEMBER_BLOCK_FAMILY + 4105

comptime XDECOMP_ROUTE_RESIDENT = 1
comptime XDECOMP_ROUTE_NMF_INVERSE = 2
comptime XDECOMP_ROUTE_POOL = 4
# The kit kinds: bit 8 = the image is resident (`x_decomp_dev_ew`, the
# kit's `resident`); the image's DK_HAS_* bits sit from bit 8 up.
comptime XDECOMP_ROUTE_KIT_RESIDENT = 8
comptime XDECOMP_ROUTE_KIT_SHIFT = 8

comptime _IPCA_SCALARS = 5
comptime _NMF_SCALARS = 4
comptime _NMF_BATCH_SCALARS = 6
comptime _NMF_BATCH_RHO = 5      # its scalars' last word: the accumulators' weight
comptime _NMF_BATCH_STORES = 3   # components_ and the two accumulators
comptime _RP_SCALARS = 4
comptime _ICA_SCALARS = 5
comptime _HANDLES = 5
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216


struct XDecompMemberSlot(Movable, Defaultable):
    var words: List[Float64]
    var fitted: Bool
    var count: Int
    var features: Int
    # IncrementalPCA: components, singular, mean, var, explained, ratio (the
    # door's six output rooms; a fit's rows are their prefixes).
    var blocks: List[List[Float32]]
    var scalars: List[Float64]
    # Resident device state (IPCAStateIds order: components, singular, mean,
    # var, explained variance), -1 none, and the entry that frees it.
    var handles: List[Int]
    var handle_entry: EntryRef
    # THE REFIT RELEASE (lane FZ, wave 6): the kinds a refit releases from outside (`_refit_released`: random
    # projections, ALS) count the calls in flight on the pool route (`users`, under the store's lock), and a
    # release asked while one runs is owed (`release_owed`) and done by the last of them (`_unpin`), as the
    # old record's capsule freed the buffer when the last running query dropped its entry.
    var users: Int
    var release_owed: Bool
    # THE SAVED SCALARS (lane cfix-e, 2026-12-06): the scalars block as a save and the fitted digest read it
    # (MEMBER_BLOCK_BY_INDEX), the fit loop's nanoseconds word zeroed (`_saved_scalars`): how long a fit ran is not
    # the model (the `fit_loop_` record kmeans and the neighbors members keep by name only), so two equal fits give
    # one digest. Rebuilt at each by-index export of the scalars of NMF, FastICA, FactorAnalysis and ALS; empty
    # otherwise. The by-name export (every Python door read, the attributes) is the live `scalars`, unchanged.
    var saved: List[Float64]
    # THE FIT LOOP RECORD (lane P3-M-XDEC, 2026-12-06): `looped` is True after a member FIT of NMF, FastICA,
    # FactorAnalysis or AlternatingLeastSquares (its scalars hold the loop's iterations and nanoseconds), False
    # after an import (a loaded model has no loop to report, as the Python door sets `fit_loop_` at fit only);
    # `loop_ms` is the float64 (iterations, milliseconds) pair a by-name export of XDECOMP_BLOCK_FIT_LOOP
    # lends (`_export_fit_loop`), valid until the state's next such export, fit, import or free.
    var looped: Bool
    var loop_ms: List[Float64]
    # THE QUERY RESULT (lane AUDIT-P3-M-XDEC, 2026-12-06): AlternatingLeastSquares recommend / similar_items as schema
    # RESULT methods (`_query_als_result`): the top-N ids (int32) and scores (float32) the member's query wrote,
    # `als_found` of them (-1: none held), exported by name right after the call (XDECOMP_BLOCK_ALS_IDS / _SCORES);
    # valid until the state's next such query, fit, import or free. The Python door's queries write into its own
    # stores (a table in dst) and never touch these.
    var als_ids: List[Int32]
    var als_scores: List[Float32]
    var als_found: Int
    # implicit's batch form (an array of ids): the answer's rows, `als_found` the width of each (rows x width,
    # row-major, exported at rank 2); -1 for one id's 1-D answer.
    var als_rows: Int
    # THE MINI-BATCH STATISTICS (lane w520-s3, 2026-12-20): MiniBatchDictionaryLearning's inner statistics A
    # (n_components_ x n_components_) and B (n_features_in_ x n_components_) and the atom resample count its last fit
    # or partial_fit ended with (scikit-learn's `_A`, `_B`), which the next partial_fit continues from; empty and 0
    # for every other kind and after an import (a partial_fit then starts them from zero on the loaded dictionary).
    var mb_a: List[Float32]
    var mb_b: List[Float32]
    var mb_counter: Int
    # BernoulliRBM gibbs' last answer (audit w743a), XDECOMP_BLOCK_RBM_DRAWN: a byte a cell, `drawn_rows` rows (-1: none
    # held), as `rbm_gibbs` wrote them; valid until the state's next gibbs, fit, import or free.
    var drawn: List[UInt8]
    var drawn_rows: Int
    # THE FIT HISTORY (lane w530-t11b, store_history): the rows the last fit of NMF, FastICA,
    # LatentDirichletAllocation or MDS kept (core/member_history.mojo), MEMBER_BLOCK_HISTORY, the last saved block
    # when kept; cleared with the fitted words (`clear`: every fit and every load starts without one).
    var history: FitHistory
    # FastICA's last fit raised an eigenvalue of the 'eigh' whitening to its floor (audit w768a; `_export_notices`);
    # False for every other kind and after a load.
    var ica_floored: Bool
    # the notice triples of a minimum covariance determinant fit (`_fit_mcd`; `_export_notices`); empty for every other
    # kind and after a load
    var mcd_told: List[Float64]
    # reweight_covariance's covariance before its consistency factor (lane w1107), XDECOMP_BLOCK_MCD_REWEIGHTED: p x p
    # words, valid until the state's next such call, fit, import or free; its support mask is in `drawn`. Empty for every
    # other kind
    var mcd_reweighted: List[Float32]
    # Isomap / LocallyLinearEmbedding under a tree word (lane w997): THE TREE over the fitted rows, built by the fit and
    # walked by every transform (`_mani_tree_ask`), and the words of `execution_` (cluster/tree_state.mojo StateTree).
    # NOT one of the fitted words (`clear` leaves it, as it leaves the handles): `_release` and `_free` drop it, so it
    # never outlives the rows it was built over. Empty for every other kind. Move-only, and so is the slot.
    var tree: StateTree

    def __init__(out self):
        self.tree = StateTree()
        self.words = List[Float64]()
        self.fitted = False
        self.count = 0
        self.features = 0
        self.blocks = List[List[Float32]]()
        self.scalars = List[Float64]()
        self.handles = List[Int](length=_HANDLES, fill=-1)
        self.handle_entry = entry_ref_unresolved()
        self.users = 0
        self.release_owed = False
        self.saved = List[Float64]()
        self.looped = False
        self.loop_ms = List[Float64]()
        self.als_ids = List[Int32]()
        self.als_scores = List[Float32]()
        self.als_found = -1
        self.als_rows = -1
        self.mb_a = List[Float32]()
        self.mb_b = List[Float32]()
        self.mb_counter = 0
        self.drawn = List[UInt8]()
        self.drawn_rows = -1
        self.history = FitHistory()
        self.ica_floored = False
        self.mcd_told = List[Float64]()
        self.mcd_reweighted = List[Float32]()

    def kind(self) -> Int:
        return Int(self.words[0])

    def clear(mut self):
        """The fitted words. Resident handles are released by `_release`
        first (never dropped here: they are device memory)."""
        self.fitted = False
        self.count = 0
        self.features = 0
        self.blocks = List[List[Float32]]()
        self.scalars = List[Float64]()
        self.saved = List[Float64]()
        self.looped = False
        self.loop_ms = List[Float64]()
        self.als_ids = List[Int32]()
        self.als_scores = List[Float32]()
        self.als_found = -1
        self.als_rows = -1
        self.mb_a = List[Float32]()
        self.mb_b = List[Float32]()
        self.mb_counter = 0
        self.drawn = List[UInt8]()
        self.drawn_rows = -1
        self.history.clear()
        self.ica_floored = False
        self.mcd_told = List[Float64]()
        self.mcd_reweighted = List[Float32]()


# THE STORE (lane stores-rest, 2026-12-11): core/member_store.mojo, the process this file carried as
# XDecompMemberStore / _slot_address / _mint / _lookup (same lock, same handle words, same refusals, same family
# word). The pool route's call counted in flight (THE REFIT RELEASE) stays one step under the lookup's lock through
# `hold` (`_lookup_pinned`); the store's other lock steps (`_release_or_owe`, `_publish_handle`, `_unpin`, the kept
# pseudo-inverse, the manifold keeps) take the same word through `lock_word()`. FREE's device handles are freed from
# the state the release returns, after the unlock (as before). V12 / 12 (audit w768a): slot ica_floored. V11 / 11
# (audit w743a): slot drawn / drawn_rows
# (BernoulliRBM gibbs' answer). V10 / 10 (lane w530-t11b): slot history (store_history
# of NMF, FastICA, LatentDirichletAllocation and MDS). V9 / 9 (lane w520-s3): slot mb_a / mb_b / mb_counter
# (MiniBatchDictionaryLearning's inner statistics for partial_fit). V8 / 8: slot als_rows (the ALS batch answer's rows).
# V7 / 7: the slot moved (generation / live from the slot
# to the store's cell; the store became MemberStoreTable[XDecompMemberSlot]). V6: slot als_ids / als_scores /
# als_found (lane AUDIT-P3-M-XDEC); V5: slot looped / loop_ms (lane P3-M-XDEC); V4: slot saved (lane cfix-e); V3:
# users / release_owed (lane FZ).
# V13 / 13 (lane w997): slot tree (the tree an Isomap or LocallyLinearEmbedding state holds, and its execution_).
# V14 / 14 (audit w1037a): slot mcd_told (the notices of a MinCovDet or EllipticEnvelope fit).
# V15 / 15 (audit w1050a): slot tree's StateTree holds its metric's map (`space`) and whether its rows were `moved`.
# V16 / 16 (lane w1107): slot mcd_reweighted.
comptime _STORE = MemberStore[XDecompMemberSlot, "MojolearnXDecompMemberStoreV16", 16, "XDecomp", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[XDecompMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _mint(var words: List[Float64]) raises -> Int:
    """A new state of these NEW words, built outside the store's lock (no fit, no device handle, no call in flight,
    no release owed), then minted. Once per construction."""
    var state = XDecompMemberSlot()
    state.words = words^
    return _STORE.mint(state^)


def _is_nmf(kind: Int) -> Bool:
    """NMF and MiniBatchNMF: one start (NEW words [1] and [2]), one width rule, one inverse_transform."""
    return kind == XDECOMP_KIND_NMF or kind == XDECOMP_KIND_MBNMF


def _is_rp(kind: Int) -> Bool:
    return kind == XDECOMP_KIND_GRP or kind == XDECOMP_KIND_SRP


def _is_kit(kind: Int) -> Bool:
    return kind >= XDECOMP_KIND_DL and kind <= XDECOMP_KIND_MBSPCA


def _is_spca(kind: Int) -> Bool:
    return kind == XDECOMP_KIND_SPCA or kind == XDECOMP_KIND_MBSPCA


def _pooled(kind: Int) -> Bool:
    """Handles of this kind are x_decomp pool ids (XD_DEV_FREE)."""
    return (_is_rp(kind) or _is_kit(kind) or kind == XDECOMP_KIND_ENVELOPE or kind == XDECOMP_KIND_ISOMAP
            or kind == XDECOMP_KIND_LLE or kind == XDECOMP_KIND_MDS or kind == XDECOMP_KIND_CMDS
            or kind == XDECOMP_KIND_ALS or kind == XDECOMP_KIND_RBM)


def _free_handles(entry: EntryRef, handles: List[Int], pool: Bool) raises:
    """Release resident device state through the entry that made it
    (`pool`: x_decomp pool ids, XD_DEV_FREE; else IncrementalPCA state ids).
    Every handle is attempted; the first failure is raised after the rest."""
    var failure = String("")
    for k in range(len(handles)):  # driver-loop: five resident state handles
        if handles[k] >= 0:
            try:
                if pool:
                    var ids: List[Int] = [handles[k]]
                    _ = entry_ref_call(entry, XD_DEV_FREE, List[Int](), ids, List[Float64]())
                else:
                    IPCANativeDriver(entry.call).free(handles[k])
            except error:
                if failure.byte_length() == 0:
                    failure = String(error)
    if failure.byte_length() > 0:
        raise Error(failure)


def _lookup_pinned(handle: Int, pin: Bool) raises -> Int:
    """The state address of a live handle (refused as the store refuses: never a stale read). `pin` (a call on the
    pool route): a kind a refit releases from outside (`_refit_released`) counts this call in flight under the same
    lock as the handle test (`hold`); the caller `_unpin`s it when the call ends (THE REFIT RELEASE). One slot fetch
    and one lock either way, once per member call."""
    if not pin:
        return _STORE.lookup(handle)
    var held = _STORE.hold(handle)
    try:
        if held.state == 0:
            raise Error(MEMBER_STORE_GONE)
        var slot = _Slot(unsafe_from_address=held.state)
        if _refit_released(slot[].kind()):
            slot[].users += 1
        return held.state
    finally:
        held.unlock()


def _free(handle: Int) raises:
    """FREE: the state swapped out under the store's lock (core/member_store.mojo `release`), its resident device
    state freed after the unlock (the device free is the kernel's, never under this store's lock), as before."""
    var gone = _STORE.release(handle)
    var pool = len(gone.words) > 0 and _pooled(gone.kind())
    try:
        _free_handles(gone.handle_entry, gone.handles, pool)
    finally:
        seam_neighbor_tree_drop(gone.tree)  # lane w997: the state's tree and its device words (none: one compare)


def _release(slot: _Slot) raises:
    """Release this state's resident device state before its words change."""
    var held = slot[].handles.copy()
    var entry = slot[].handle_entry
    slot[].handles = List[Int](length=_HANDLES, fill=-1)
    slot[].handle_entry = entry_ref_unresolved()
    # lane w997: the state's tree was built over the rows that are about to change (none: one compare)
    try:
        seam_neighbor_tree_drop(slot[].tree)
        slot[].tree.started()
    finally:
        _free_handles(entry, held, _pooled(slot[].kind()))


# THE REFIT RELEASE (lane FZ, wave 6). The old doors' refit dropped the model's resident record before the fit
# (f2ed0dbf1e bindings/rp_native_door.mojo:53, bindings/als_native_door.mojo:90 `decomp_resident_drop`), but the
# device buffer went back only when the last reference to its record entry went: a query running on another
# thread held its entry through its native call (rp_native_door.mojo:191, :204 `_ = held`; als_native_door.mojo
# `door.keep` of the entry, kept to :143 / :222 `door.keep_alive()`), so its capsule
# (bindings/native_resident_capsule.mojo) freed the buffer when that query finished, and at once when none ran.
# Here: a call on the pool route of such a kind is counted in flight (`_lookup_pinned(..., True)`, `_unpin`), and
# XDECOMP_DEVICE_RELEASE frees the copies now when none runs, else leaves them to the last running call. Peak:
# the old door's (no concurrent query: freed before the new fit allocates; one running: freed when it ends).


@always_inline
def _refit_released(kind: Int) -> Bool:
    """The kinds whose refit releases the held state's device copies from outside the state's own calls
    (XDECOMP_DEVICE_RELEASE): the random projections and ALS, the two whose old doors dropped at fit."""
    return _is_rp(kind) or kind == XDECOMP_KIND_ALS


def _take_handles(slot: _Slot) -> List[Int]:
    """Under the store's lock: this state's device handles taken out (-1 left in place, the list not
    reallocated); the caller frees them after the lock."""
    var held = List[Int](capacity=_HANDLES)
    for k in range(len(slot[].handles)):  # driver-loop: five resident state handles
        held.append(slot[].handles[k])
        slot[].handles[k] = -1
    return held^


def _release_or_owe(slot: _Slot) raises:
    """XDECOMP_DEVICE_RELEASE (a refit's first step): this state's device copies freed now when no call runs on
    it, else owed to the last running call (`_unpin`), which keeps reading live buffers until it ends."""
    var lock = _STORE.lock_word()
    var held = List[Int]()
    var entry = entry_ref_unresolved()
    shared_slot_lock(lock)
    try:
        if slot[].users > 0:
            slot[].release_owed = True
        else:
            held = _take_handles(slot)
            entry = slot[].handle_entry
            slot[].handle_entry = entry_ref_unresolved()
    finally:
        shared_slot_unlock(lock)
    if len(held) > 0:
        _free_handles(entry, held, _pooled(slot[].kind()))


def _publish_handle(slot: _Slot, k: Int, handle: Int, entry: EntryRef) raises -> Int:
    """A device copy a query just made of slot `k` kept for the state's later calls, under the store's lock
    (lane FZ). When another call running on this state at the same time kept one first (two first queries on
    two threads), that one is returned and the caller frees `handle` (one copy kept, none leaked: the old
    record's hold replaced its entry and the loser's capsule freed that buffer). Once per state and slot."""
    var lock = _STORE.lock_word()
    var kept = handle
    shared_slot_lock(lock)
    try:
        if slot[].handles[k] >= 0:
            kept = slot[].handles[k]
        else:
            slot[].handles[k] = handle
            slot[].handle_entry = entry
    finally:
        shared_slot_unlock(lock)
    return kept


def _unpin(slot: _Slot) raises:
    """The end of a call `_lookup_pinned` pinned: one call fewer in flight; the last one does a release owed
    meanwhile (the device free after the lock, as `_free`'s)."""
    var lock = _STORE.lock_word()
    var held = List[Int]()
    var entry = entry_ref_unresolved()
    shared_slot_lock(lock)
    try:
        slot[].users -= 1
        if slot[].users == 0 and slot[].release_owed:
            slot[].release_owed = False
            held = _take_handles(slot)
            entry = slot[].handle_entry
            slot[].handle_entry = entry_ref_unresolved()
    finally:
        shared_slot_unlock(lock)
    if len(held) > 0:
        _free_handles(entry, held, _pooled(slot[].kind()))


def _kind_name(kind: Int) -> String:
    if kind == XDECOMP_KIND_NMF:
        return String("NMF")
    if kind == XDECOMP_KIND_GRP:
        return String("GaussianRandomProjection")
    if kind == XDECOMP_KIND_SRP:
        return String("SparseRandomProjection")
    if kind == XDECOMP_KIND_ICA:
        return String("FastICA")
    if kind == XDECOMP_KIND_FA:
        return String("FactorAnalysis")
    if kind == XDECOMP_KIND_DL:
        return String("DictionaryLearning")
    if kind == XDECOMP_KIND_MBDL:
        return String("MiniBatchDictionaryLearning")
    if kind == XDECOMP_KIND_CODER:
        return String("SparseCoder")
    if kind == XDECOMP_KIND_SPCA:
        return String("SparsePCA")
    if kind == XDECOMP_KIND_MBSPCA:
        return String("MiniBatchSparsePCA")
    if kind == XDECOMP_KIND_ENVELOPE:
        return String("EllipticEnvelope")
    if kind == XDECOMP_KIND_LDA:
        return String("LatentDirichletAllocation")
    if kind == XDECOMP_KIND_ISOMAP:
        return String("Isomap")
    if kind == XDECOMP_KIND_LLE:
        return String("LocallyLinearEmbedding")
    if kind == XDECOMP_KIND_MDS:
        return String("MDS")
    if kind == XDECOMP_KIND_CMDS:
        return String("ClassicalMDS")
    if kind == XDECOMP_KIND_ALS:
        return String("AlternatingLeastSquares")
    if kind == XDECOMP_KIND_MBNMF:
        return String("MiniBatchNMF")
    if kind == XDECOMP_KIND_RBM:
        return String("BernoulliRBM")
    return String("IncrementalPCA")


def _name(slot: _Slot) -> String:
    return _kind_name(slot[].kind())


from core.member_refusals import member_dense_f32 as _dense, member_not_fitted as _not_fitted, member_whole_views as _whole


# ---------------------------------------------------------------- THE RESIDENT ROUTE (lane vdf-scope-neural3)
# A GPU image exports its device pool as a scope transport (x_decomp/member_store.mojo `x_decomp_store_v1`); the
# member's UNPACK (bindings/member_xdecomp_boundary_door.mojo `_store_route`) puts it in `route.fifth` with
# SEQ_ROUTE_STORE. On such a route the kinds below answer MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE and read their X
# through `_rows` (core/seq_member_rows.mojo `member_rows_open`, prefix "x_decomp"): with a scope and a pin the
# whole X is put ONCE in the scope's cache and each fold is taken ON THE DEVICE into a fresh pool id that the
# kind's resident operations read in place (a slot of this store IS a pool id); without a pin the fold is
# gathered on the host cores (the block the search would have gathered). Same words in the same order either
# way, so the same bits as the host-input route and the CPU column (whose image exports no store).
# Kinds that read X this way: the random projections (fit: shape; transform / inverse_transform: XD_RP_PROJECT
# word 5, the X pool id), the dictionary-learning kit (DictionaryLearning, MiniBatchDictionaryLearning,
# SparsePCA, MiniBatchSparsePCA fit; every kit query), the robust covariance kit (EllipticEnvelope / MinCovDet
# fit and queries), and the manifold kit (Isomap, LLE, MDS fit; Isomap / LLE transform).
# IncrementalPCA (lane vdf-scope-neural4): IPCA_FIT / IPCA_QUERY's `source` word is `-(id + 1)` of the fold's
# pool id; the owner slices each fit batch from it on the device (x_decomp/ipca_owner.mojo `_resident_rows`).
# NMF (lane vdf-scope-neural4): NMF_FIT / NMF_INVERSE's `source` word likewise; the negativity test and the
# device solver read the pool id in place (x_decomp/nmf_owner.mojo, `DecompDev.nmf_solve_pool`).
# LatentDirichletAllocation reads the X pool id through XD_LDA int word 13. SparseCoder's fit reads X's width only (its transform is a kit
# query). FastICA and FactorAnalysis
# read the X pool id through the last int word of XD_ICA_FIT / XD_ICA_PROJECT / XD_FA_FIT / XD_FA_QUERY.
comptime XDECOMP_STORE_PREFIX = "x_decomp"


def _rows_kind(kind: Int) -> Bool:
    """The kinds that read X through `_rows` (the note above)."""
    return (kind == XDECOMP_KIND_IPCA or kind == XDECOMP_KIND_NMF or _is_rp(kind) or kind == XDECOMP_KIND_ICA or kind == XDECOMP_KIND_FA or kind == XDECOMP_KIND_LDA
            or _is_kit(kind)
            or kind == XDECOMP_KIND_ENVELOPE or _is_mani(kind) or kind == XDECOMP_KIND_MBNMF
            or kind == XDECOMP_KIND_RBM)


def _rows(call: _Call, estimator: String) raises -> SeqRows:
    """The call's X (module note above): `rows.x` a host address, or `-(id + 1)` of a pool id this call reads in
    place; `rows.n` the rows it covers (the row index's length, else X's). Close with `seq_rows_close`."""
    if not seq_rows_route(call[].route):
        _whole(call, estimator)
        return SeqRows(call[].x.rows, call[].x.cols, call[].x.data, 0)
    return member_rows_open(call, 0, estimator, String(XDECOMP_STORE_PREFIX))


def _pool_of(rows: SeqRows) -> Int:
    """The pool id `rows` reads, -1 for a host X."""
    return -(rows.x + 1) if rows.x < 0 else -1


def _host_x(rows: SeqRows) -> Int:
    """The host address `rows` reads, 0 for a resident X (its pool id goes in the request's `source_pool`)."""
    return rows.x if rows.x >= 0 else 0


def _kit_x(mut kit: DKit, rows: SeqRows) -> Int:
    """The call's X in the kit: the borrowed host words, or the pool id read in place (`borrow_device`: a host
    matrix by route, downloaded only where a host step reads it, so every route is the borrowed X's)."""
    if rows.x >= 0:
        return kit.borrow(rows.x, rows.n, rows.d)
    return kit.borrow_device(_pool_of(rows), rows.n, rows.d)


def _address(slot: _Slot, block: Int) -> Int:
    return Int(slot[].blocks[block].unsafe_ptr())


def _kit_block_at(slot: _Slot, block: Int) -> Int:
    """A dictionary-learning block's words: SparseCoder's lent dictionary (an XDECOMP_CODER_LENT fit keeps no
    block of its own) is at NEW word [8]; every other block is the state's. Read at an upload, an export and a
    SparseCoder query only (never on another kind's query)."""
    if block >= len(slot[].blocks):
        return Int(slot[].words[8])
    return _address(slot, block)


# ---------------------------------------------------------------- IncrementalPCA


def _fit_ipca(slot: _Slot, call: _Call) raises:
    """THE RESIDENT ROUTE wrapper (lane vdf-scope-neural4): `_fit_ipca_rows` over the call's rows (`_rows`)."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    var held = _rows(call, estimator)
    try:
        _fit_ipca_rows(slot, call, held)
    finally:
        seq_rows_close(call, held)


def _fit_ipca_rows(slot: _Slot, call: _Call, held: SeqRows) raises:
    """IPCA_FIT over `held`: a host X address, or `-(id + 1)` of the fold's pool id (the request's `source`
    word, core/ipca_native_provider.mojo `_ipca_source_pool`), whose batches the owner slices on the device."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    var rows = held.n
    var cols = call[].x.cols
    var batch_given = not (slot[].words[3] < 0.0)
    var batch = ipca_batch_size(batch_given, Int(slot[].words[3]) if batch_given else 0, cols)  # RUN, as the door
    var requested = -1 if slot[].words[1] < 0.0 else Int(slot[].words[1])
    var route = call[].route
    var keep = (route.flags & XDECOMP_ROUTE_RESIDENT) != 0
    _release(slot)
    slot[].clear()
    # The door's six rooms (core/ipca_native_state.mojo IPCAOutputRoom).
    slot[].blocks.append(List[Float32](length=max(cols * cols, 1), fill=Float32(0)))
    for _ in range(5):  # driver-loop: five vector outputs
        slot[].blocks.append(List[Float32](length=max(cols, 1), fill=Float32(0)))
    var outputs = IPCAOutputs(_address(slot, 0), _address(slot, 1), _address(slot, 2), _address(slot, 3),
        _address(slot, 4), _address(slot, 5))
    var driver = IPCANativeDriver(route.entry.call)
    var result = driver.fit(IPCAFitRequest(held.x, rows, cols, requested, batch, outputs^, keep))
    if result.kept:
        for k in range(_HANDLES):  # driver-loop: five resident state handles
            slot[].handles[k] = result.state.values[k]
        slot[].handle_entry = route.entry
    slot[].count = result.count
    slot[].features = cols
    slot[].scalars = [Float64(result.count), Float64(cols), Float64(rows), result.noise, Float64(batch)]
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _query_rows(slot, call, False, held)


def _partial_ipca(slot: _Slot, call: _Call) raises:
    """`IncrementalPCA.partial_fit` (bindings/ipca_native_door.mojo `ipca_partial_fit`, recoverable at the parent of
    the switch commit): IPCA_PARTIAL over this call's X with the previous state's blocks (and, on the resident
    route, its kept device copies as the request's ids) into this state's six new rooms; this state keeps the
    result (and the kept device copies) as a fit does. The previous state is read only."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    var requested = -1
    var seen = 0
    var previous_state = 0
    if call[].param_count == 0:
        # THE STATE'S OWN PARTIAL FIT (lane fam2-e, 2026-12-06: the C library and the Mojo API, whose state is the
        # estimator): the three words are this state's own, as the Python door reads them from the estimator
        # (n_components from NEW word [1], n_samples_seen_ from the fitted scalars, 0 before the first batch) and the
        # previous state is THIS one. Its blocks and device copies are read by the driver call below and replaced
        # only after it (`_release`, `clear` and the new rooms come after the call), so reading itself is reading
        # the previous fit, as the door reads the estimator's published arrays.
        requested = -1 if slot[].words[1] < 0.0 else Int(slot[].words[1])
        seen = Int(slot[].scalars[2]) if slot[].fitted else 0
        previous_state = call[].state
    elif call[].param_count != XDECOMP_IPCA_PARTIAL_WORDS or not call[].params:
        raise Error("mojolearn: internal error (please report it): an IncrementalPCA partial_fit takes three words (n_components, n_samples_seen, "
            + "the previous state)")
    else:
        var w = _F64P(unsafe_from_address=call[].params)
        requested = -1 if w[unsafe_offset=0] < 0.0 else Int(w[unsafe_offset=0])
        seen = Int(w[unsafe_offset=1])
        previous_state = Int(w[unsafe_offset=2])
    var held = _rows(call, estimator)  # (lane w928: a pool id too, a lent batch's or a fold's: `ipca_partial_step` x_dev)
    try:
        var rows = held.n
        var cols = call[].x.cols
        var route = call[].route
        var resident = (route.flags & XDECOMP_ROUTE_RESIDENT) != 0
        # The door's six rooms (core/ipca_native_state.mojo IPCAOutputRoom), new: the previous state's stay its own.
        var blocks = List[List[Float32]]()
        blocks.append(List[Float32](length=max(cols * cols, 1), fill=Float32(0)))
        for _ in range(5):  # driver-loop: five vector outputs
            blocks.append(List[Float32](length=max(cols, 1), fill=Float32(0)))
        var outputs = IPCAOutputs(Int(blocks[0].unsafe_ptr()), Int(blocks[1].unsafe_ptr()),
            Int(blocks[2].unsafe_ptr()), Int(blocks[3].unsafe_ptr()), Int(blocks[4].unsafe_ptr()),
            Int(blocks[5].unsafe_ptr()))
        var dummy = Int(blocks[0].unsafe_ptr())
        var previous = IPCAPrevious(dummy, dummy, dummy, dummy)
        var previous_count = 0
        var previous_features = cols
        var ids = IPCAStateIds()
        if ipca_reads_previous(seen):  # RUN, as the door
            if previous_state == 0:
                raise Error("mojolearn: internal error (please report it): an IncrementalPCA partial_fit after the first batch reads the previous state")
            var prior = _Slot(unsafe_from_address=_STORE.lookup(previous_state))
            if not prior[].fitted or prior[].kind() != XDECOMP_KIND_IPCA:
                raise Error("NotFittedError: the previous IncrementalPCA state is not fitted")
            previous_count = prior[].count
            previous_features = prior[].features
            previous = IPCAPrevious(_address(prior, 0), _address(prior, 1), _address(prior, 2), _address(prior, 3))
            if resident:
                for k in range(4):  # driver-loop: the four prior-state device copies the door's owners lent
                    ids.values[k] = prior[].handles[k]
        var driver = IPCANativeDriver(route.entry.call)
        var result = driver.partial(IPCAPartialRequest(held.x, rows, cols, requested, seen, previous_count,
            previous_features, previous^, outputs^, resident, ids^, resident))
        _release(slot)
        slot[].clear()
        slot[].blocks = blocks^
        if result.kept:
            for k in range(_HANDLES):  # driver-loop: five resident state handles
                slot[].handles[k] = result.state.values[k]
            slot[].handle_entry = route.entry
        slot[].count = result.count
        slot[].features = cols
        slot[].scalars = [Float64(result.count), Float64(cols), Float64(seen + rows), result.noise, 0.0]
        slot[].fitted = True
    finally:
        seq_rows_close(call, held)


def _prepared(slot: _Slot, call: _Call, k: Int, block: Int, count: Int) raises -> Int:
    """The resident handle of one fitted block: the fit's kept copy, else
    prepared once (the door's `ipca_owner_operand`), else -1 (per call)."""
    if slot[].handles[k] >= 0 or (call[].route.flags & XDECOMP_ROUTE_RESIDENT) == 0:
        return slot[].handles[k]
    # One state is driven through one route (its plan's): the entry that
    # prepares is the entry that frees.
    var handle = IPCANativeDriver(call[].route.entry.call).prepare(_address(slot, block), count)
    if handle < 0:
        return handle
    # a concurrent first query of this state prepared one first (`_publish_handle`): ours goes now, unread
    var kept = _publish_handle(slot, k, handle, call[].route.entry)
    if kept != handle:
        IPCANativeDriver(call[].route.entry.call).free(handle)
    return kept


def _query(slot: _Slot, call: _Call, inverse: Bool) raises:
    """THE RESIDENT ROUTE wrapper (lane vdf-scope-neural4): `_query_rows` over the call's rows (`_rows`)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _dense(call[].x, "X", estimator)
    var held = _rows(call, estimator)
    try:
        _query_rows(slot, call, inverse, held)
    finally:
        seq_rows_close(call, held)


def _query_rows(slot: _Slot, call: _Call, inverse: Bool, held: SeqRows) raises:
    """transform (X -> rows x n_components_) or inverse_transform (rows x
    n_components_ -> rows x n_features_in_) through the route's entry, over
    `held` (a host address or `-(id + 1)` of a pool id read in place)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _dense(call[].x, "X", estimator)
    _dense(call[].dst, "the output buffer", estimator)
    var rows = held.n
    var count = slot[].count
    var features = slot[].features
    # RUN, as the door (x_decomp/ipca_run.mojo)
    if not inverse:
        ipca_check_features(features, call[].x.cols)
    else:
        ipca_check_inverse(call[].x.cols, count)
    var width = features if inverse else count
    if call[].dst.rows != rows or call[].dst.cols != width:
        raise Error("ValueError: the output buffer holds " + String(width) + " values per row of X")
    # wave 4i: whiten from a caller's `call.params` (the kind's four words), as the public door read it per call
    var whiten = _kit_words(slot, call)[unsafe_offset=2] != 0.0
    var resident = (call[].route.flags & XDECOMP_ROUTE_RESIDENT) != 0
    var ids = IPCAStateIds()
    if resident:
        # Only these three blocks are read by a query (the door's rule).
        ids.values[0] = _prepared(slot, call, 0, 0, count * features)
        ids.values[2] = _prepared(slot, call, 2, 2, features)
        if whiten:
            ids.values[4] = _prepared(slot, call, 4, 4, count)
    var request = IPCAQueryRequest(held.x, rows, features, count, _address(slot, 2), _address(slot, 0),
        _address(slot, 4), call[].dst.data, inverse, whiten, resident, ids^)
    IPCANativeDriver(call[].route.entry.call).query(request)


#: IncrementalPCA's schema queries (lane w530-t16): TRANSFORM query 1 get_covariance, 2 get_precision, the codes of
#: PCA's factor-model queries (x_decomp/fa_owner.mojo FA_COVARIANCE / FA_PRECISION).
comptime _IPCA_COVARIANCE = 1
comptime _IPCA_PRECISION = 2


def _derived_ipca(slot: _Slot, call: _Call) raises:
    """IncrementalPCA.get_covariance / get_precision (scikit-learn's _BasePCA methods, which IncrementalPCA inherits),
    d x d into `dst`, no X: ONE BODY with PCA's (decomposition/decomposition_member.mojo `_pca_factor`), the factor
    model cov = sum_k max(ev_k - noise, 0) c_k c_k^T + noise I (each c_k scaled by sqrt(ev_k) first when whiten is
    True) run by FactorAnalysis's query body (x_decomp/fa_owner.mojo `pca_factor_query_run`) through the TSVD decomp
    provider the route carries in `second`. Read from the fitted blocks (components_ 0, mean_ 2, explained_variance_ 4)
    and noise_variance_ (scalar 3): nothing is stored at fit; once per call, one request, one provider call."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    var op = call[].block
    if op != _IPCA_COVARIANCE and op != _IPCA_PRECISION:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IncrementalPCA member derives query 1 (get_covariance) or 2 (get_precision)")
    _dense(call[].dst, "the output buffer", estimator)
    var d = slot[].features
    if call[].dst.rows != d or call[].dst.cols != d:
        raise Error("ValueError: the output buffer holds n_features_in_ values per row")
    # whiten as the transform reads it (the caller's current words, else the state's NEW word 2)
    var whiten = _kit_words(slot, call)[unsafe_offset=2] != 0.0
    var scalars: List[Float64] = [slot[].scalars[3], Float64(1.0) if whiten else Float64(0.0), 0.0]
    var request = TSVDFitRequest(0, _address(slot, 0), _address(slot, 4), _address(slot, 2), call[].dst.data, 0, d,
        slot[].count, op, 0, False, Int(scalars.unsafe_ptr()), False, TSVD_PCA_FACTOR, PCAFoldStore())
    _ = TSVDNativeDriver(call[].route.second.call).fit(request)
    _ = len(scalars)  # the scalar words live past the call


# ---------------------------------------------------------------- NMF


comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _nmf_args(words: _F64P, rows: Int, features: Int, update_h: Bool, history: Int = 0) -> NmfArgs:
    # The door's `_regs` (scaled by this call's rows) and `NmfArgs`, from the 13 NMF words (the state's NEW
    # words, or a TRANSFORM's `call.params`: no copy either way). `history`: a fit's FitHistory address (lane
    # w530-t11b), 0 for a transform.
    var regs = nmf_regularization(rows, features, words[unsafe_offset=7], words[unsafe_offset=8], words[unsafe_offset=9])
    return NmfArgs(words[unsafe_offset=4], update_h, Int(words[unsafe_offset=5]), words[unsafe_offset=6], regs.l1w, regs.l1h,
        regs.l2w, regs.l2h, words[unsafe_offset=10] != 0.0, Int(words[unsafe_offset=11]), history)


#: NMF fit keywords (lane P3-M-XDEC): the option-word layout core/schema/xdecomp.json gives the fit / fit_transform
#: params W (matrix_words 3: [3] given, [4] rows, [5] cols) and H (matrix_words 0: [0] given, [1] rows, [2] cols),
#: packed in that order, so W's float32 values (two per word) start at word 6 and H's right after W's.
comptime _NMF_OPTION_H = 0
comptime _NMF_OPTION_W = 3
comptime _NMF_OPTION_HEAD = 6
#: A missing W or H under init='custom' (lane AUDIT-P3-M-XDEC): the Python door's text, its admission of None
#: (bindings/member_xdecomp_boundary_door.mojo:3279 `decomp_admit(w_given, ...)` -> bindings/admitted_input_unpack.mojo
#: `classical_view` -> bindings/sequential_inputs_door.mojo:170, a None root: "inputs must contain numeric scalars").
#: Lane P3-M-XDEC's own ValueError text replaced.
comptime _NMF_CUSTOM_MISSING = "TypeError: inputs must contain numeric scalars"


def _nmf_custom(call: _Call, estimator: String, mut w: MemberMatrix, mut h: MemberMatrix) raises:
    """init='custom' on the C path: W and H from the fit's option words (`call.params`, MEMBER_FIT_OPTIONS), as views
    of their packed float32 values (no copy: the words are 8-byte aligned and outlive the fit call). Python's door
    admits both (`nmf_public_fit_transform`: `decomp_admit(W)`, `decomp_admit(H)`), so a missing one is refused in
    its admission's words for None (`_NMF_CUSTOM_MISSING`)."""
    var count = call[].param_count
    var o = _F64P(unsafe_from_address=call[].params)
    if count < _NMF_OPTION_HEAD or o[unsafe_offset=_NMF_OPTION_W] == 0.0 or o[unsafe_offset=_NMF_OPTION_H] == 0.0:
        raise Error(_NMF_CUSTOM_MISSING)
    var w_rows = Int(o[unsafe_offset=_NMF_OPTION_W + 1])
    var w_cols = Int(o[unsafe_offset=_NMF_OPTION_W + 2])
    var h_rows = Int(o[unsafe_offset=_NMF_OPTION_H + 1])
    var h_cols = Int(o[unsafe_offset=_NMF_OPTION_H + 2])
    var w_at = _NMF_OPTION_HEAD
    var h_at = w_at + member_words_f32_slots(w_rows * w_cols)
    if h_at + member_words_f32_slots(h_rows * h_cols) > count:
        raise Error("mojolearn: internal error (please report it): an NMF fit's option words hold W and H after their six header words")
    w = MemberMatrix(call[].params + 8 * w_at, w_rows, w_cols)
    h = MemberMatrix(call[].params + 8 * h_at, h_rows, h_cols)


@fieldwise_init
struct _NmfStart(Copyable, Movable):
    """Where a factorization starts: the component count, the initialization code, and the addresses of a given W and
    H (-1: not given)."""
    var components: Int
    var init: Int
    var w: Int
    var h: Int


def _nmf_start(slot: _Slot, call: _Call, estimator: String, n: Int, d: Int) raises -> _NmfStart:
    """The start of an NMF or MiniBatchNMF fit over n rows of d features, from NEW words [1] and [2] (moved unchanged
    out of `_fit_nmf_rows`, lane w736: MiniBatchNMF's fit and partial_fit read the same words)."""
    var init = Int(slot[].words[2])
    if init == NMF_INIT_GIVEN:
        var w_view = call[].y
        var h_view = call[].weights
        if (call[].flags & MEMBER_FIT_OPTIONS) != 0:
            # THE FIT KEYWORDS W AND H (lane P3-M-XDEC; C_LIBRARY_PASS3_SPEC.md 2.4: the C library and the Mojo API,
            # `fit(X, W=..., H=...)`): the schema packs each as matrix_words into this fit's option words
            # (core/schema/xdecomp.json NMF fit / fit_transform params), read in place as float32 (`_nmf_custom`)
            _nmf_custom(call, estimator, w_view, h_view)
        elif not w_view.given() or not h_view.given():
            # a C fit with init='custom' given no keywords at all (the Python door always lends both): W and H None
            raise Error(_NMF_CUSTOM_MISSING)
        _dense(w_view, "W", estimator)
        _dense(h_view, "H", estimator)
        # RUN: the door's custom shape check; n_components is H's rows
        var given = nmf_check_custom(n, d, w_view.rows, w_view.cols, h_view.rows, h_view.cols)
        return _NmfStart(given, init, w_view.data, h_view.data)
    var nc_auto = slot[].words[1] < 0.0
    var nc = nmf_components(nc_auto, 0 if nc_auto else Int(slot[].words[1]), d)
    if init > NMF_INIT_NNDSVDAR:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown NMF init code " + String(init))
    # RUN (x_decomp/nmf_native_run.mojo): the default route and the nndsvd bound, the door's same function.
    return _NmfStart(nc, nmf_fit_init(init, nc, n, d), -1, -1)


def _holds_fit_output(call: _Call) -> Bool:
    """A fit_transform asked with no dst and a result list (MEMBER_FIT_OUTPUT_HELD, the C root's
    `_fit_output_after_fit`): with init='custom' the width is the rows of H, a fit keyword no sizing before the fit
    reads. The fit then holds its W and hands it over. Once per fit."""
    return call[].fit_output == MEMBER_OP_TRANSFORM and not call[].dst.given() and call[].result_sink != 0


def _export_notices(slot: _Slot, call: _Call):
    """MEMBER_BLOCK_NOTICES by name (core/member_notices.mojo): the family's notices, read from the words a fit keeps
    (none after an import or a partial_fit, which ran no fit), in scikit-learn's order: an NMF fit by the
    multiplicative update from init='nndsvd', an NMF or MiniBatchNMF fit that max_iter ended with tol > 0 (its
    ConvergenceWarning), a FastICA fit whose 'eigh' whitening raised an eigenvalue to its floor (`ica_floored`), and a
    MinCovDet or EllipticEnvelope fit's own (`mcd_told`: rows not of full rank, a determinant that rose).
    rows 0: none, for every other kind too. `loop_ms` holds the triples until the state's next export of it, fit,
    import or free."""
    var words = List[Float64]()
    if slot[].looped and _is_nmf(slot[].kind()):
        if (slot[].kind() == XDECOMP_KIND_NMF and slot[].words[3] == 1.0
                and slot[].words[2] == Float64(NMF_INIT_NNDSVD)):
            member_notice_add(words, MEMBER_NOTICE_NMF_NNDSVD_ZEROS)
        if slot[].words[6] > 0.0 and slot[].scalars[2] == Float64(Int(slot[].words[5])):
            member_notice_add(words, MEMBER_NOTICE_MAX_ITER_REACHED, slot[].scalars[2])
    if slot[].ica_floored:
        member_notice_add(words, MEMBER_NOTICE_ICA_SMALL_VALUES)
    for k in range(len(slot[].mcd_told)):  # small-loop(a robust covariance fit's notices: two triples at most)
        words.append(slot[].mcd_told[k])
    var rows = len(words) // MEMBER_NOTICE_WORDS
    slot[].loop_ms = words^
    call[].dst = MemberMatrix(Int(slot[].loop_ms.unsafe_ptr()), rows, MEMBER_NOTICE_WORDS, MEMBER_F64)


def _fit_nmf(slot: _Slot, call: _Call) raises:
    """THE RESIDENT ROUTE wrapper (lane vdf-scope-neural4): `_fit_nmf_rows` over the call's rows (`_rows`)."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    var held = _rows(call, estimator)
    try:
        _fit_nmf_rows(slot, call, held)
    finally:
        seq_rows_close(call, held)


def _fit_nmf_rows(slot: _Slot, call: _Call, held: SeqRows) raises:
    """NMF_FIT over `held`: a host X address, or `-(id + 1)` of the fold's pool id (the request's `source` word,
    core/nmf_native_provider.mojo `_nmf_source_pool`), which the negativity test and the device solver read in
    place."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    var init = Int(slot[].words[2])
    var given = init == NMF_INIT_GIVEN
    # init='custom' (NMF_INIT_GIVEN, wave 4c): W in `call.y`, H in `call.weights` (the door's admitted W and H,
    # read by address as the door's request reads them); any other init takes no weights.
    if call[].weights.rows > 0 and not given:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    var n = held.n
    var d = call[].x.cols
    var start = _nmf_start(slot, call, estimator, n, d)
    var nc = start.components
    init = start.init
    var w_given = start.w
    var h_given = start.h
    var w_output = 0
    var w_scratch = List[Float32]()
    var hold = _holds_fit_output(call)
    var made = MemberMadeSlot(call, n, nc)  # lane w1042: W in a slot this fit makes, when a composition asks for one
    var held_w = List[UInt8]()
    if made.asked:
        w_output = made.word()  # (n and nc are positive)
    elif hold:
        held_w = List[UInt8](unsafe_uninit_length=n * nc * 4)  # nmf_run writes every word before a successful return
        w_output = Int(held_w.unsafe_ptr())
    elif call[].fit_output == MEMBER_OP_TRANSFORM:
        # W of the fit itself, written in the fit call (the door's fit_transform).
        _dense(call[].dst, "the output buffer", estimator)
        if call[].dst.rows != n or call[].dst.cols != nc:
            raise Error("ValueError: the output buffer holds n_components values per row of X")
        w_output = call[].dst.data
    else:
        # the old door's NMFScratch (core/nmf_native_state.mojo at f2ed0dbf1e): unfilled, nmf_run writes every
        # output word before a successful return and a refusal publishes nothing of it
        w_scratch = List[Float32](unsafe_uninit_length=max(n * nc, 1))
        w_output = Int(w_scratch.unsafe_ptr())
    _release(slot)
    slot[].clear()
    slot[].blocks.append(List[Float32](length=max(nc * d, 1), fill=Float32(0)))
    var h_output = _address(slot, 0)
    # MEMBER_X_FINITE (wave 4c): the caller's admission found X finite, no entry test (the door's
    # `not admitted.finite`); 0 tests as before.
    var test = (call[].flags & MEMBER_X_FINITE) == 0
    # store_history (lane w530-t11b): NEW word 12, read once per fit; cd keeps one row a sweep [violation] (max_iter
    # rows at most), mu one row an error test [error, iteration] (every 10 iterations: max_iter / 10 + 1 rows)
    var cd = Int(slot[].words[3]) == 0
    var max_iter = max(Int(slot[].words[5]), 0)
    var history = _history_begin(slot, slot[].words[12] != 0.0, 1 if cd else 2,
                                 max_iter if cd else max_iter // 10 + 1)
    var request = nmf_fit_request(held.x, w_given, h_given, w_output, h_output, n, d, nc, init,
        Int(slot[].words[3]), _nmf_args(_F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr())), n, d, True,
        history), test)
    var result = NMFNativeDriver(call[].route.entry.call).fit(request)
    _ = w_scratch^
    if test:
        admitted_finite_refuse(result.finite, estimator)
    # mu with tol <= 0 (or fewer than 10 iterations) tests no error inside its loop: the history keeps no rows (as
    # the SGD family's with tol None); the final error and the iterations are reconstruction_err_ and n_iter_
    # already, never recorded a second time under history_
    slot[].count = nc
    slot[].features = d
    # word 4 (wave 4c): the solver loop's nanoseconds, the door's `fit_loop_` (result.loop_ns)
    slot[].scalars = [Float64(nc), Float64(d), Float64(result.iterations), result.error, Float64(result.loop_ns)]
    slot[].fitted = True
    slot[].looped = True  # `fit_loop_` (XDECOMP_BLOCK_FIT_LOOP): words 2 and 4
    if made.asked:
        made.answer(call)
    elif hold:
        dense_f32_result_take(call[].result_sink, n, nc, held_w^)


def _query_nmf(slot: _Slot, call: _Call, inverse: Bool) raises:
    """THE RESIDENT ROUTE wrapper (lane vdf-scope-neural4): `_query_nmf_rows` over the call's rows (`_rows`)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _dense(call[].x, "X", estimator)
    var held = _rows(call, estimator)
    try:
        _query_nmf_rows(slot, call, inverse, held)
    finally:
        seq_rows_close(call, held)


def _query_nmf_rows(slot: _Slot, call: _Call, inverse: Bool, held: SeqRows) raises:
    """transform (the solver with H fixed: X -> W, rows x n_components_) or
    inverse_transform (W H: rows x n_components_ -> rows x n_features_in_), over `held`."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _dense(call[].x, "X", estimator)
    _dense(call[].dst, "the output buffer", estimator)
    var rows = held.n
    var nc = slot[].count
    var d = slot[].features
    var width = d if inverse else nc
    if inverse:
        if (call[].route.flags & XDECOMP_ROUTE_NMF_INVERSE) == 0:
            raise Error("NotImplementedError: mojolearn NMF: the installed library does not hold "
                        + "inverse_transform; reinstall Mojolearn")
        decomp_gemm_check(call[].x.cols, nc)
    else:
        nmf_check_features(call[].x.cols, d)
    if call[].dst.rows != rows or call[].dst.cols != width:
        raise Error("ValueError: the output buffer holds " + String(width) + " values per row of X")
    var driver = NMFNativeDriver(call[].route.entry.call)
    if inverse:
        driver.inverse(NMFInverseRequest(held.x, _address(slot, 0), call[].dst.data, rows, d, nc))
        return
    # The H output of a transform is this call's own scratch, as the old door's per-call NMFScratch(nc, d)
    # (bindings/nmf_native_door.mojo `_run` at f2ed0dbf1e; core/nmf_native_state.mojo: unfilled, every word
    # written by nmf_run). It was kept in the state and shared by concurrent transforms of one model (GIL
    # released): never write state from a query.
    var h_scratch = List[Float32](unsafe_uninit_length=max(nc * d, 1))
    var scratch = Int(h_scratch.unsafe_ptr())
    # The settings of this transform (wave 4c): the caller's current words in `call.params` when given (the
    # door read them per call), else the state's NEW words.
    var words_at = Int(slot[].words.unsafe_ptr())
    if call[].param_count != 0:
        if call[].param_count != XDECOMP_NMF_PARAM_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an NMF transform takes 13 parameter words")
        words_at = call[].params
    var words = _F64P(unsafe_from_address=words_at)
    var test = (call[].flags & MEMBER_X_FINITE) == 0
    var request = NMFFitRequest(held.x, scratch, _address(slot, 0), call[].dst.data, scratch, rows, d, nc,
        NMF_TRANSFORM, Int(words[unsafe_offset=3]), _nmf_args(words, rows, d, False), test)
    var result = driver.fit(request)
    # lane w849: the iterations this solve ran, answered in the call and never kept in the state (a query writes no
    # state): decomposition/forms_entry.mojo `_nmf_fixed_h` returns them
    call[].value = Float64(result.iterations)
    _ = len(h_scratch)  # this call's scratch lives past the run that writes it
    if test:
        admitted_finite_refuse(result.finite, estimator)


# ---------------------------------------------------------------- MiniBatchNMF (lane w736)
# scikit-learn 1.9.1 sklearn/decomposition/_nmf.py MiniBatchNMF over NMF_BATCH (x_decomp/nmf_batch_owner.mojo). Its
# first thirteen NEW words are NMF's (the module note), so its start, its W and H keywords and its inverse_transform are
# NMF's own code. The state keeps the two accumulators of its last fit or partial_fit beside components_, and the weight
# they keep at a step, which the first fit fixes (scikit-learn's `_components_numerator`, `_components_denominator`,
# `_rho`): a later partial_fit, on this state or on a loaded one, goes on from them.


def _nmf_batch_args(words: _F64P, batch: Int, rho: Float64) -> NmfBatchArgs:
    """The solver's options from the nineteen NEW words; `batch` the rows of a mini-batch, `rho` the accumulators'
    weight."""
    var max_iter = Int(words[unsafe_offset=5])
    var solve = Int(words[unsafe_offset=18])
    return NmfBatchArgs(words[unsafe_offset=4], words[unsafe_offset=6], words[unsafe_offset=7], words[unsafe_offset=8], words[unsafe_offset=9], rho, max_iter, batch, Int(words[unsafe_offset=14]),
                        words[unsafe_offset=16] != 0.0, Int(words[unsafe_offset=17]), solve if solve > 0 else max_iter)


def _fit_nmf_batch(slot: _Slot, call: _Call, partial: Bool) raises:
    """MiniBatchNMF's fit (fit_output TRANSFORM: fit_transform) or, `partial`, its partial_fit."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    var held = _rows(call, estimator)
    try:
        _fit_nmf_batch_rows(slot, call, held, partial)
    finally:
        seq_rows_close(call, held)


def _fit_nmf_batch_rows(slot: _Slot, call: _Call, held: SeqRows, partial: Bool) raises:
    """The fit runs into its own stores and the state takes them when it is done: a refused fit or partial_fit leaves
    the state as it was."""
    var estimator = _name(slot)
    var words = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    if call[].weights.rows > 0 and Int(words[unsafe_offset=2]) != NMF_INIT_GIVEN:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and (partial or call[].fit_output != MEMBER_OP_TRANSFORM):
        member_unsupported(estimator, call[].fit_output)
    var n = held.n
    var d = call[].x.cols
    var goes_on = partial and slot[].fitted
    var what = NMF_BATCH_FIT
    var start = _NmfStart(slot[].count, NMF_INIT_GIVEN, 0, 0)
    var rho = 0.0
    if goes_on:
        nmf_batch_check_features(d, slot[].features)
        what = NMF_BATCH_NEXT
        rho = slot[].scalars[_NMF_BATCH_RHO]
    else:
        start = _nmf_start(slot, call, estimator, n, d)
        if partial:
            what = NMF_BATCH_FIRST
        rho = nmf_batch_rho(words[unsafe_offset=15], min(Int(words[unsafe_offset=13]), n), n)
    var nc = start.components
    var w_output = 0
    var hold = _holds_fit_output(call)
    var made = MemberMadeSlot(call, n, nc)  # lane w1042, as `_fit_nmf_rows`
    var held_w = List[UInt8]()
    if made.asked:
        w_output = made.word()
    elif hold:
        held_w = List[UInt8](unsafe_uninit_length=n * nc * 4)  # the fit writes every word before a successful return
        w_output = Int(held_w.unsafe_ptr())
    elif call[].fit_output == MEMBER_OP_TRANSFORM:
        # W of the fit itself, written in the fit call
        _dense(call[].dst, "the output buffer", estimator)
        if call[].dst.rows != n or call[].dst.cols != nc:
            raise Error("ValueError: the output buffer holds n_components values per row of X")
        w_output = call[].dst.data
    # components_, the numerator and the denominator, once per call: the last ones to go on from, else blank
    var stores = List[List[Float32]](capacity=_NMF_BATCH_STORES)
    for k in range(_NMF_BATCH_STORES):  # driver-loop: over the three fitted matrices
        if goes_on:
            stores.append(slot[].blocks[k].copy())
        else:
            stores.append(List[Float32](length=max(nc * d, 1), fill=Float32(0)))
    var h_output = Int(stores[0].unsafe_ptr())
    var h_initial = h_output if goes_on else max(start.h, 0)
    # a partial_fit is one mini-batch, the whole of its X
    var batch = n if partial else min(Int(words[unsafe_offset=13]), n)
    var test = (call[].flags & MEMBER_X_FINITE) == 0
    var result = NMFNativeDriver(call[].route.entry.call).batch(NMFBatchRequest(held.x, max(start.w, 0), h_initial,
        w_output, h_output, Int(stores[1].unsafe_ptr()), Int(stores[2].unsafe_ptr()), n, d, nc, start.init, what,
        Int(words[unsafe_offset=11]), test, _nmf_batch_args(words, batch, rho)))
    if test:
        admitted_finite_refuse(result.finite, estimator)
    var passes = -1.0  # n_iter_ and reconstruction_err_ are a fit's: absent before one, kept by a partial_fit after one
    var error = -1.0
    var steps = result.steps
    if goes_on:
        passes = slot[].scalars[2]
        error = slot[].scalars[3]
        steps += Int(slot[].scalars[4])
    elif not partial:
        var per_pass = (n + batch - 1) // batch
        passes = Float64((steps + per_pass - 1) // per_pass)
        error = result.error
    _release(slot)
    slot[].clear()
    slot[].blocks = stores^
    slot[].count = nc
    slot[].features = d
    slot[].scalars = [Float64(nc), Float64(d), passes, error, Float64(steps), rho]
    slot[].fitted = True
    slot[].looped = not partial  # a fit ran (`_export_notices`)
    if made.asked:
        made.answer(call)
    elif hold:
        dense_f32_result_take(call[].result_sink, n, nc, held_w^)


def _transform_nmf_batch(slot: _Slot, call: _Call) raises:
    """transform: W of X's rows for the fitted H, by at most transform_max_iter updates (max_iter when None)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _dense(call[].x, "X", estimator)
    _dense(call[].dst, "the output buffer", estimator)
    var d = slot[].features
    nmf_batch_check_features(call[].x.cols, d)
    var held = _rows(call, estimator)
    try:
        var n = held.n
        if call[].dst.rows != n or call[].dst.cols != slot[].count:
            raise Error("ValueError: the output buffer holds " + String(slot[].count) + " values per row of X")
        var test = (call[].flags & MEMBER_X_FINITE) == 0
        var result = NMFNativeDriver(call[].route.entry.call).batch(NMFBatchRequest(held.x, 0, _address(slot, 0),
            call[].dst.data, 0, 0, 0, n, d, slot[].count, NMF_INIT_GIVEN, NMF_BATCH_SOLVE, 0, test,
            _nmf_batch_args(_kit_words(slot, call), n, 0.0)))
        if test:
            admitted_finite_refuse(result.finite, estimator)
    finally:
        seq_rows_close(call, held)


def _export_nmf_batch(slot: _Slot, call: _Call) raises:
    """Blocks, in index order: 0 the scalars [n_components_, n_features_in_, n_iter_, reconstruction_err_ (both -1
    before a fit), n_steps_, rho]; 1 components_; 2 the numerator and 3 the denominator, each n_components_ x
    n_features_in_. By name only, one word of the scalars each: XDECOMP_BLOCK_MBNMF_PASSES and _ERROR."""
    var block = call[].block
    if block == XDECOMP_BLOCK_MBNMF_PASSES or block == XDECOMP_BLOCK_MBNMF_ERROR:
        var passes = block == XDECOMP_BLOCK_MBNMF_PASSES
        if slot[].scalars[2] < 0.0:
            raise Error("AttributeError: 'MiniBatchNMF' object has no attribute '"
                        + (String("n_iter_") if passes else String("reconstruction_err_")) + "'")
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + 8 * (2 if passes else 3), 1, 1, MEMBER_F64)
        return
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0 and block >= 0 and block <= _NMF_BATCH_STORES:
        block = MEMBER_BLOCK_SCALARS if block == 0 else XDECOMP_BLOCK_COMPONENTS + block - 1
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block >= XDECOMP_BLOCK_COMPONENTS and block < XDECOMP_BLOCK_COMPONENTS + _NMF_BATCH_STORES:
        call[].dst = MemberMatrix(_address(slot, block - XDECOMP_BLOCK_COMPONENTS), slot[].count, slot[].features)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a MiniBatchNMF member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 1 + _NMF_BATCH_STORES


def _nmf_block_taken(slot: _Slot, call: _Call) raises -> List[Float32]:
    """The float32 matrix an NMF or MiniBatchNMF import lends in `call.x`, copied once through a span of its checked
    extents (no zero fill first, no raw copy); the address itself is the member ABI's (`MemberMatrix.data`)."""
    var size = call[].x.rows * call[].x.cols
    var values = List[Float32](capacity=size)
    if size > 0:
        _dense(call[].x, "a fitted block", _name(slot))
        values.extend(Span(unsafe_ptr=_F32P(unsafe_from_address=call[].x.data), length=size))
    return values^


def _import_nmf_batch(slot: _Slot, call: _Call) raises:
    var block = call[].block
    if slot[].fitted or len(slot[].blocks) != _NMF_BATCH_STORES:
        slot[].clear()
        for _ in range(_NMF_BATCH_STORES):  # driver-loop: over the three fitted matrices
            slot[].blocks.append(List[Float32]())
    if block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != _NMF_BATCH_SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the MiniBatchNMF scalars block is six host float64 words")
        var scalars = List[Float64](capacity=_NMF_BATCH_SCALARS)
        scalars.extend(Span(unsafe_ptr=_F64P(unsafe_from_address=call[].x.data), length=_NMF_BATCH_SCALARS))
        slot[].scalars = scalars^
    elif block >= XDECOMP_BLOCK_COMPONENTS and block < XDECOMP_BLOCK_COMPONENTS + _NMF_BATCH_STORES:
        slot[].blocks[block - XDECOMP_BLOCK_COMPONENTS] = _nmf_block_taken(slot, call)
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a MiniBatchNMF member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _NMF_BATCH_SCALARS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted MiniBatchNMF state needs its scalars block")
    var nc = Int(slot[].scalars[0])
    var d = Int(slot[].scalars[1])
    if (nc < 1 or d < 1 or len(slot[].blocks[0]) != nc * d or len(slot[].blocks[1]) != nc * d
            or len(slot[].blocks[2]) != nc * d):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted MiniBatchNMF state needs every fitted block, of the fitted sizes")
    slot[].count = nc
    slot[].features = d
    slot[].fitted = True


def _saved_scalars(slot: _Slot, timing: Int) -> MemberMatrix:
    """THE SAVED SCALARS (lane cfix-e): the scalars block of a by-index export (a save, the fitted digest), with the
    fit loop's nanoseconds word `timing` zeroed, as an import without it reads it (each import here takes 0 there).
    The time a fit took is how the fit ran, not the model: kept in the block it made two equal fits two digests
    (capi_smoke 2026-12-05: NMF, FactorAnalysis, AlternatingLeastSquares). A copy of the few scalar words (plus
    the recorded losses or log-likelihoods) once per by-index export, never on a fit or a query; the by-name export
    (the Python doors' reads, the attributes) stays the live block. The view is valid until the next by-index
    export of this state's scalars, its next fit, import or free."""
    slot[].saved = slot[].scalars.copy()
    if timing < len(slot[].saved):
        slot[].saved[timing] = 0.0
    return MemberMatrix(Int(slot[].saved.unsafe_ptr()), 1, len(slot[].saved), MEMBER_F64)


# ---------------------------------------------------------------- THE FIT HISTORY (lane w530-t11b)
# store_history of NMF, FastICA, LatentDirichletAllocation and MDS on the core's one mechanism
# (core/member_history.mojo): the fit begins the table once (`_history_begin`, after the slot's `clear`), the solver
# adds its rows through the address the request carries, the export lends it by name and as the walk's last block
# when kept (`_export_history`), and an import takes it back (`history_import`, before the walk's DONE).
# Where the keyword is packed: NMF NEW word 12, LatentDirichletAllocation NEW word 15 and MDS NEW word 14 (their
# fits' option words hold W / H and init; LDA's partial_fit reads its call words by count); FastICA the FIT option
# word 0 (core/schema/xdecomp.json "fit_option": 0).
comptime _ICA_FIT_OPTION_HISTORY = 0
#: FastICA's whiten_solver (lane w768): FIT option word 1, 0 'eigh' (what every fit ran before, and what a caller who
#: sends no options gets), 1 'svd' (x_decomp/ica_owner.mojo ICA_WHITEN_*). Read once a fit.
comptime _ICA_FIT_OPTION_WHITEN_SOLVER = 1


def _history_begin(slot: _Slot, asked: Bool, columns: Int, max_rows: Int) -> Int:
    """The FitHistory address a fit's request carries: 0 (nothing allocated, the solver's old statements) unless
    `asked`. Once per fit, after the slot's `clear`."""
    if not asked:
        return 0
    slot[].history.begin(columns, max_rows)
    return slot[].history.address()


def _export_history(slot: _Slot, call: _Call, held: Int):
    """MEMBER_BLOCK_HISTORY by name or as the walk's last index (`held` the walk's count with it): rows 0 when the
    fit kept none (the schema's none_when_empty reads None)."""
    history_export(slot[].history, call)
    call[].out_cols = held


def _export_nmf(slot: _Slot, call: _Call) raises:
    var block = call[].block
    var by_index = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0
    var held = 2 + history_walk_count(slot[].history)  # a kept history is the walk's last block (lane w530-t11b)
    if by_index:
        if block < 0 or block >= held:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an NMF member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else (XDECOMP_BLOCK_COMPONENTS if block == 1 else MEMBER_BLOCK_HISTORY)
    if block == MEMBER_BLOCK_HISTORY:
        _export_history(slot, call, held)
        return
    if block == MEMBER_BLOCK_SCALARS and by_index:
        call[].dst = _saved_scalars(slot, 4)  # word 4: the solver loop's nanoseconds
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == XDECOMP_BLOCK_COMPONENTS:
        call[].dst = MemberMatrix(_address(slot, 0), slot[].count, slot[].features)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an NMF member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = held


def _import_nmf(slot: _Slot, call: _Call) raises:
    var block = call[].block
    if slot[].fitted or len(slot[].blocks) != 1:
        slot[].clear()
        slot[].blocks.append(List[Float32]())
    if block == MEMBER_BLOCK_HISTORY:
        history_import(slot[].history, call)  # a saved history, the walk's last block (lane w530-t11b)
    elif block == MEMBER_BLOCK_SCALARS:
        var given = call[].x.rows * call[].x.cols
        if not call[].x.dense_host(MEMBER_F64) or (given != _NMF_SCALARS and given != _NMF_SCALARS + 1):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the NMF scalars block is four (or five) host float64 words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        # word 4, the fit's loop nanoseconds (wave 4c), is 0 when not given
        slot[].scalars = List[Float64](length=_NMF_SCALARS + 1, fill=0.0)
        for index in range(given):  # driver-loop: four or five fitted scalars
            slot[].scalars[index] = source[unsafe_offset=index]
    elif block == XDECOMP_BLOCK_COMPONENTS:
        slot[].blocks[0] = _nmf_block_taken(slot, call)
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an NMF member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _NMF_SCALARS + 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted NMF state needs its scalars block")
    var nc = Int(slot[].scalars[0])
    var d = Int(slot[].scalars[1])
    if nc < 1 or d < 1 or len(slot[].blocks[0]) != nc * d:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted NMF state needs every fitted block, of the fitted sizes")
    slot[].count = nc
    slot[].features = d
    slot[].fitted = True


# ---------------------------------------------------------------- FastICA


def _fit_ica(slot: _Slot, call: _Call) raises:
    """THE RESIDENT ROUTE wrapper (lane vdf-scope-neural3): `_fit_ica_rows` over the call's rows (`_rows`)."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    var held = _rows(call, estimator)
    try:
        _fit_ica_rows(slot, call, held)
    finally:
        seq_rows_close(call, held)


def _fit_ica_rows(slot: _Slot, call: _Call, held: SeqRows) raises:
    """`FastICA._fit` (the old door bindings/ica_native_unpack.mojo `ica_fit`, deleted wave 4b): one
    ICAFitRequest through the route's operations table; with
    `fit_output = MEMBER_OP_TRANSFORM` the sources go to `dst` in the fit
    call (the door's `project`)."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    var n = held.n
    var d = call[].x.cols
    decomp_min_samples(n, d, "FastICA")
    var code = Int(slot[].words[2])
    var smaller = min(n, d)
    var nc = smaller
    if code != 0 and slot[].words[1] >= -0.5:
        nc = min(Int(slot[].words[1]), smaller)
    if nc < 0:
        raise Error("ValueError: negative dimensions are not allowed")
    var cols = d if code != 0 else nc
    # A given w_init (words [9 .. 11], lane mf-nbr6): `ica_fit`'s shape check, in its words.
    # (lane parity-main G04) the schema form's w_init holds its values in the state's words (`_start_address`)
    var start = _start_address(slot, 9, XDECOMP_ICA_PARAM_COUNT, 9)
    if start != 0 and (Int(slot[].words[10]) != nc or Int(slot[].words[11]) != nc):
        raise Error("w_init has invalid shape -- should be (" + String(nc) + ", " + String(nc) + ")")
    var project = call[].fit_output == MEMBER_OP_TRANSFORM
    var sources = 0
    if project:
        _dense(call[].dst, "the output buffer", estimator)
        if call[].dst.rows != n or call[].dst.cols != nc:
            raise Error("ValueError: the output buffer holds n_components values per row of X")
        sources = call[].dst.data
    slot[].clear()
    # components, mixing, whitening, mean: the door's four output arrays.
    slot[].blocks.append(List[Float32](length=max(nc * cols, 1), fill=Float32(0)))
    slot[].blocks.append(List[Float32](length=max(cols * nc, 1), fill=Float32(0)))
    slot[].blocks.append(List[Float32](length=(nc * d) if code != 0 else 0, fill=Float32(0)))
    slot[].blocks.append(List[Float32](length=d if code != 0 else 0, fill=Float32(0)))
    # lane w520-s3a: W, the unmixing matrix (scikit-learn's `_unmixing`, which `fastica` returns), block 4: one nc x nc
    # copy the solve already holds, written once per fit; not a saved block (a loaded state has none)
    slot[].blocks.append(List[Float32](length=max(nc * nc, 1), fill=Float32(0)))
    var spare = _address(slot, 0)
    # the fixed-point loop's nanoseconds (the door's `fit_loop_`; the solver times its loop either way, the word
    # only receives it): scalars word 5
    var loop_ns = List[Int](length=1, fill=0)
    # store_history (lane w530-t11b): the FIT option word 0, read once per fit; one row [lim] a fixed-point
    # iteration (parallel: max_iter rows; deflation: max_iter per component, each closed by end_group)
    var deflation = Int(slot[].words[3]) != 0
    var max_iter = max(Int(slot[].words[6]), 1)
    var history = _history_begin(slot, history_asked(call, _ICA_FIT_OPTION_HISTORY), 1,
                                 max_iter * (nc if deflation else 1))
    var request = ICAFitRequest(_host_x(held), start, spare, _address(slot, 1),
        _address(slot, 2) if code != 0 else spare, _address(slot, 3) if code != 0 else spare,
        sources if project else spare,
        n, d, nc, code, Int(slot[].words[8]), Int(slot[].words[3]), Int(slot[].words[4]),
        Int(slot[].words[6]), project, slot[].words[5], slot[].words[7], Int(loop_ns.unsafe_ptr()), _pool_of(held),
        _address(slot, 4), history, Int(fit_option(call, _ICA_FIT_OPTION_WHITEN_SOLVER)))
    var iterations = ica_fit_call(call[].route.entry, request)
    slot[].ica_floored = iterations < 0  # the 'eigh' whitening raised an eigenvalue to its floor (audit w768a)
    if iterations < 0:
        iterations = -iterations - 1
    if history != 0:
        slot[].history.finish_groups(0)  # deflation: the component column (0-based); parallel: no groups, no column
    slot[].count = nc
    slot[].features = d
    slot[].scalars = [Float64(nc), Float64(d), Float64(iterations), Float64(code), Float64(cols), Float64(loop_ns[0])]
    slot[].fitted = True
    slot[].looped = True  # `fit_loop_` (XDECOMP_BLOCK_FIT_LOOP): words 2 and 5


def _query_ica(slot: _Slot, call: _Call, inverse: Bool) raises:
    """THE RESIDENT ROUTE wrapper (lane vdf-scope-neural3): `_query_ica_rows` over the call's rows (`_rows`)."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    var held = _rows(call, estimator)
    try:
        _query_ica_rows(slot, call, inverse, held)
    finally:
        seq_rows_close(call, held)


def _query_ica_rows(slot: _Slot, call: _Call, inverse: Bool, held: SeqRows) raises:
    """`ica_project`: transform (X - mean_) components_^T, inverse_transform
    X mixing_^T (+ mean_), with the door's inner-dimension refusal."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _dense(call[].x, "X", estimator)
    _dense(call[].dst, "the output buffer", estimator)
    var rows = held.n
    var width = call[].x.cols
    var nc = slot[].count
    var cols = Int(slot[].scalars[4])
    var whiten = slot[].scalars[3] != 0.0
    # components_ is nc x cols, mixing_ cols x nc.
    var matrix_rows = cols if inverse else nc
    decomp_gemm_check(width, nc if inverse else cols)
    if call[].dst.rows != rows or call[].dst.cols != matrix_rows:
        raise Error("ValueError: the output buffer holds " + String(matrix_rows) + " values per row of X")
    var matrix = _address(slot, 1 if inverse else 0)
    var request = ICAProjectRequest(_host_x(held), matrix, _address(slot, 3) if whiten else matrix,
        call[].dst.data, inverse, rows, width, matrix_rows, whiten, _pool_of(held))
    ica_project_call(call[].route.entry, request)


def _export_ica(slot: _Slot, call: _Call) raises:
    var block = call[].block
    var by_index = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0
    var nc = slot[].count
    var d = slot[].features
    var cols = Int(slot[].scalars[4])
    var whiten = slot[].scalars[3] != 0.0
    var whitening = whiten and len(slot[].blocks[2]) == nc * d
    # THE BLOCKS THIS STATE HOLDS, in index order (lane cfix-e): scalars, components_, mixing_, then whitening_
    # (whitening, when kept) and mean_ (whitening). The count was 5 for every state, so a save or the fitted
    # digest of a whiten=False state asked for blocks it has not and was refused.
    var held = 3 + (1 if whitening else 0) + (1 if whiten else 0)
    # lane w520-s3a: W (`_unmixing`, block 4) is the LAST saved block when the state holds it (a fit since this lane,
    # or a file saved from one); a file saved before holds none and loads without it
    var unmixing = len(slot[].blocks) > 4 and len(slot[].blocks[4]) == nc * nc and nc > 0
    if unmixing:
        held += 1
    # lane w530-t11b: a kept history (store_history) is the walk's last block, after W
    var kept = history_walk_count(slot[].history)
    held += kept
    if by_index:
        if block < 0 or block >= held:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FastICA member has no fitted block index " + String(block))
        if kept == 1 and block == held - 1:
            block = MEMBER_BLOCK_HISTORY
        elif unmixing and block == held - 1 - kept:
            block = XDECOMP_BLOCK_COMPONENTS + 4
        elif block == 0:
            block = MEMBER_BLOCK_SCALARS
        elif block < 3 or whitening:
            block = XDECOMP_BLOCK_COMPONENTS + block - 1
        else:
            block = XDECOMP_BLOCK_COMPONENTS + 3  # index 3 without whitening_ kept: mean_
    if block == MEMBER_BLOCK_HISTORY:
        _export_history(slot, call, held)
        return
    if block == MEMBER_BLOCK_SCALARS and by_index:
        call[].dst = _saved_scalars(slot, 5)  # word 5: the fixed-point loop's nanoseconds
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == XDECOMP_BLOCK_COMPONENTS:
        call[].dst = MemberMatrix(_address(slot, 0), nc, cols)
    elif block == XDECOMP_BLOCK_COMPONENTS + 1:
        call[].dst = MemberMatrix(_address(slot, 1), cols, nc)
    elif block == XDECOMP_BLOCK_COMPONENTS + 2 and whitening:
        call[].dst = MemberMatrix(_address(slot, 2), nc, d)
    elif block == XDECOMP_BLOCK_COMPONENTS + 3 and whiten:
        call[].dst = MemberMatrix(_address(slot, 3), 1, d)
    elif block == XDECOMP_BLOCK_COMPONENTS + 4 and unmixing:
        # lane w520-s3a: `_unmixing` (W), the last saved block when held (`unmixing` above)
        call[].dst = MemberMatrix(_address(slot, 4), nc, nc)
    elif block == XDECOMP_BLOCK_COMPONENTS + 4:
        raise Error("AttributeError: 'FastICA' object has no attribute '_unmixing'")
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FastICA member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = held


def _import_ica(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    var block = call[].block
    if slot[].fitted or len(slot[].blocks) != 5:
        slot[].clear()
        for _ in range(5):  # driver-loop: five fitted blocks (lane w520-s3a: W the fifth, absent in older files)
            slot[].blocks.append(List[Float32]())
    if block == MEMBER_BLOCK_HISTORY:
        history_import(slot[].history, call)  # a saved history, the walk's last block (lane w530-t11b)
    elif block == MEMBER_BLOCK_SCALARS:
        var given = call[].x.rows * call[].x.cols
        if not call[].x.dense_host(MEMBER_F64) or (given != _ICA_SCALARS and given != _ICA_SCALARS + 1):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the FastICA scalars block is five (or six) host float64 words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        # word 5, the fit's loop nanoseconds, is 0 when not given
        slot[].scalars = List[Float64](length=_ICA_SCALARS + 1, fill=0.0)
        for index in range(given):  # driver-loop: five or six fitted scalars
            slot[].scalars[index] = source[unsafe_offset=index]
    elif block >= XDECOMP_BLOCK_COMPONENTS and block <= XDECOMP_BLOCK_COMPONENTS + 4:
        var size = call[].x.rows * call[].x.cols
        var words = List[Float32](length=size, fill=0.0)
        if size > 0:
            _dense(call[].x, "a fitted block", estimator)
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=size)
        slot[].blocks[block - XDECOMP_BLOCK_COMPONENTS] = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FastICA member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _ICA_SCALARS + 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted FastICA state needs its scalars block")
    var nc = Int(slot[].scalars[0])
    var d = Int(slot[].scalars[1])
    var cols = Int(slot[].scalars[4])
    var whiten = slot[].scalars[3] != 0.0
    if (nc < 1 or d < 1 or cols < 1 or len(slot[].blocks[0]) != nc * cols or len(slot[].blocks[1]) != cols * nc
            or (whiten and len(slot[].blocks[3]) != d)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted FastICA state needs every fitted block, of the fitted sizes")
    slot[].count = nc
    slot[].features = d
    slot[].fitted = True


# ---------------------------------------------------------------- FactorAnalysis

comptime _FA_TRANSFORM = 0
comptime _FA_SCORE_SAMPLES = 3
comptime _FA_SCORE = 4
comptime _FA_SCALARS = 4   # n_components_, n_features_in_, n_iter_, the EM loop's nanoseconds; then loglike_
#: FactorAnalysis' FIT option words (lane w749b; core/schema/xdecomp.json "pack": {"fit_option": 0 / 1 / 2}; its NEW
#: words end in noise_variance_init's tail, so nothing more is packed there): svd_method (0 'lapack', the exact
#: method and the word a caller who sends no options gets; 1 'randomized'), iterated_power and random_state's low 32
#: bits (0 for None: an unseeded fit is fixed). Read once a fit.
comptime _FA_FIT_OPTION_SVD = 0
comptime _FA_FIT_OPTION_POWER = 1
comptime _FA_FIT_OPTION_SEED = 2


def _fit_fa(slot: _Slot, call: _Call) raises:
    """THE RESIDENT ROUTE wrapper (lane vdf-scope-neural3): `_fit_fa_rows` over the call's rows (`_rows`)."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    var held = _rows(call, estimator)
    try:
        _fit_fa_rows(slot, call, held)
    finally:
        seq_rows_close(call, held)


def _fit_fa_rows(slot: _Slot, call: _Call, held: SeqRows) raises:
    """`FactorAnalysis.fit` (the old door bindings/fa_native_unpack.mojo `fa_fit`, deleted wave 4b): psi0 (ones, or the
    noise_variance_init words), one FAFitRequest through the route's table,
    the EM log-likelihoods kept after the scalars."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    var n = held.n
    var d = call[].x.cols
    var max_iter = Int(slot[].words[2])
    # RUN (x_decomp/fa_native_run.mojo): the door's plan and refusals.
    var plan = fa_fit_plan(d, slot[].words[1] >= 0.5, Int(slot[].words[1]), max_iter)
    var nc = plan.nc
    var given = Int(slot[].words[5])
    var psi0 = List[Float32](length=max(d, 1), fill=Float32(1.0))
    if given >= 0:
        fa_check_noise_init(given, d)
        for j in range(d):  # driver-loop: over the features' initial noise variances (model structure)
            psi0[j] = fa_psi_word(slot[].words[XDECOMP_FA_PARAM_COUNT + j])
    # after the initial noise variances, as the door refused (wave 4b: its order)
    fa_check_count(nc)
    slot[].clear()
    slot[].blocks.append(List[Float32](length=max(nc * d, 1), fill=Float32(0)))
    slot[].blocks.append(List[Float32](length=max(d, 1), fill=Float32(0)))
    slot[].blocks.append(List[Float32](length=max(d, 1), fill=Float32(0)))
    var ll = List[Float64](length=plan.loglike, fill=Float64(0))
    var rotation = Int(slot[].words[3])
    # the EM loop's nanoseconds (the door's `fit_loop_`; the driver times its loop either way): scalars word 3
    var loop_ns = List[Int](length=1, fill=0)
    var request = FAFitRequest(_host_x(held), Int(psi0.unsafe_ptr()), _address(slot, 0), _address(slot, 1),
        _address(slot, 2), Int(ll.unsafe_ptr()), n, d, nc, max_iter, rotation, slot[].words[4],
        Int(loop_ns.unsafe_ptr()), _pool_of(held), fit_option(call, _FA_FIT_OPTION_SVD) != 0.0,
        Int(fit_option(call, _FA_FIT_OPTION_POWER)), Int(fit_option(call, _FA_FIT_OPTION_SEED)))
    var iterations = fa_fit_call(call[].route.entry, request)
    _ = psi0^
    if iterations == 0:
        # The door's `_fit_store` refusal with no fitted W.
        slot[].clear()
        fa_fit_refuse(iterations, rotation)
    var scalars = List[Float64](capacity=_FA_SCALARS + iterations)
    scalars.append(Float64(nc))
    scalars.append(Float64(d))
    scalars.append(Float64(iterations))
    scalars.append(Float64(loop_ns[0]))
    for k in range(iterations):  # driver-loop: over the EM iterations' log-likelihoods
        scalars.append(ll[k])
    _ = ll^
    slot[].scalars = scalars^
    slot[].count = nc
    slot[].features = d
    slot[].fitted = True
    slot[].looped = True  # `fit_loop_` (XDECOMP_BLOCK_FIT_LOOP): words 2 and 3
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _query_fa_rows(slot, call, _FA_TRANSFORM, held)


def _query_fa(slot: _Slot, call: _Call, op: Int) raises:
    """THE RESIDENT ROUTE wrapper (lane vdf-scope-neural3): `_query_fa_rows` over the call's rows (`_rows`)."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    var held = _rows(call, estimator)
    try:
        _query_fa_rows(slot, call, op, held)
    finally:
        seq_rows_close(call, held)


def _query_fa_rows(slot: _Slot, call: _Call, op: Int, held: SeqRows) raises:
    """`fa_query`: transform (rows x n_components_), score_samples (rows x
    1) or score (`call.value`), with the door's broadcast refusal."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _dense(call[].x, "X", estimator)
    # (lane w876: a y is not read, as scikit-learn's score(X, y=None): a scorer hands every estimator one; the same in
    # MinCovDet's and LatentDirichletAllocation's below)
    if op == _FA_SCORE and call[].weights.rows > 0:
        raise Error("TypeError: FactorAnalysis.score takes no sample_weight")
    var n = held.n
    var width = call[].x.cols
    var nc = slot[].count
    var d = slot[].features
    fa_check_width(d, n, width)
    var dst = _address(slot, 0)
    if op != _FA_SCORE:
        _dense(call[].dst, "the output buffer", estimator)
        var wanted = nc if op == _FA_TRANSFORM else 1
        if call[].dst.rows != n or call[].dst.cols != wanted:
            raise Error("ValueError: the output buffer holds " + String(wanted) + " values per row of X")
        dst = call[].dst.data
    var request = FAQueryRequest(op, _host_x(held), _address(slot, 0), _address(slot, 1), _address(slot, 2), dst,
        n, d, nc, _pool_of(held))
    var value = fa_query_call(call[].route.entry, request)
    if op == _FA_SCORE:
        call[].value = value


def _derived_fa(slot: _Slot, call: _Call) raises:
    """TRANSFORM with MEMBER_DERIVED (wave 4b, the old door's `fa_query` ops 1 / 2): get_covariance or
    get_precision of the fitted state into `dst` (d x d), no X read: the same FAQueryRequest (X's word the
    components' address, rows 0, as the door's `spare`) through the same table entry."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    var op = call[].block
    if op != 1 and op != 2:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FactorAnalysis member derives block 1 (get_covariance) or 2 (get_precision)")
    _dense(call[].dst, "the output buffer", estimator)
    var d = slot[].features
    if call[].dst.rows != d or call[].dst.cols != d:
        raise Error("ValueError: the output buffer holds n_features_in_ values per row")
    var spare = _address(slot, 0)
    var request = FAQueryRequest(op, spare, spare, _address(slot, 1), _address(slot, 2), call[].dst.data,
        0, d, slot[].count, -1)
    _ = fa_query_call(call[].route.entry, request)


def _export_fa(slot: _Slot, call: _Call) raises:
    var block = call[].block
    var by_index = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0
    if by_index:
        if block < 0 or block > 3:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FactorAnalysis member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else XDECOMP_BLOCK_COMPONENTS + block - 1
    if block == MEMBER_BLOCK_SCALARS and by_index:
        call[].dst = _saved_scalars(slot, 3)  # word 3: the EM loop's nanoseconds
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == XDECOMP_BLOCK_COMPONENTS:
        call[].dst = MemberMatrix(_address(slot, 0), slot[].count, slot[].features)
    elif block == XDECOMP_BLOCK_COMPONENTS + 1 or block == XDECOMP_BLOCK_COMPONENTS + 2:
        call[].dst = MemberMatrix(_address(slot, block - XDECOMP_BLOCK_COMPONENTS), 1, slot[].features)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FactorAnalysis member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 4


def _import_fa(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    var block = call[].block
    if slot[].fitted or len(slot[].blocks) != 3:
        slot[].clear()
        for _ in range(3):  # driver-loop: three fitted blocks
            slot[].blocks.append(List[Float32]())
    if block == MEMBER_BLOCK_SCALARS:
        var count = call[].x.rows * call[].x.cols
        if not call[].x.dense_host(MEMBER_F64) or count < _FA_SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the FactorAnalysis scalars block is four or more host float64 words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=count, fill=0.0)
        for index in range(count):  # driver-loop: the fitted scalars and log-likelihoods
            slot[].scalars[index] = source[unsafe_offset=index]
    elif block >= XDECOMP_BLOCK_COMPONENTS and block <= XDECOMP_BLOCK_COMPONENTS + 2:
        var size = call[].x.rows * call[].x.cols
        var words = List[Float32](length=size, fill=0.0)
        if size > 0:
            _dense(call[].x, "a fitted block", estimator)
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=size)
        slot[].blocks[block - XDECOMP_BLOCK_COMPONENTS] = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FactorAnalysis member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) < _FA_SCALARS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted FactorAnalysis state needs its scalars block")
    var nc = Int(slot[].scalars[0])
    var d = Int(slot[].scalars[1])
    if (nc < 1 or d < 1 or len(slot[].blocks[0]) != nc * d or len(slot[].blocks[1]) != d
            or len(slot[].blocks[2]) != d):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted FactorAnalysis state needs every fitted block, of the fitted sizes")
    slot[].count = nc
    slot[].features = d
    slot[].fitted = True


# ---------------------------------------------------------------- the dictionary-learning kit
# DictionaryLearning (9), MiniBatchDictionaryLearning (10), SparseCoder (11),
# SparsePCA (12), MiniBatchSparsePCA (13): the door's typed kit RUN
# (core/dict_learning_run.mojo over core/decomp_kit_run.mojo `DKit`),
# the kit built from the route words the admit read from the image's entries
# (`decomp_kit_unpack`). Fitted operands stay on the device across queries
# as the door's resident record keeps them (pool ids in `handles`: 0
# components_, 1 mean_, 2 the Gram of components_), freed at refit, import
# and free through the same entry.

comptime _KIT_GRAM = 2


def _kit(call: _Call) -> DKit:
    """`decomp_kit_unpack(entries)` from the route words: the image's x_decomp
    entry (resolved at admit), its residency and its DK_HAS_* bits."""
    var flags = call[].route.flags
    return DKit(call[].route.entry, True, (flags & XDECOMP_ROUTE_KIT_RESIDENT) != 0, flags >> XDECOMP_ROUTE_KIT_SHIFT)


def _four(a: Int, b: Int, c: Int, d: Int) -> List[Float64]:
    var words = List[Float64](capacity=4)
    words.append(Float64(a))
    words.append(Float64(b))
    words.append(Float64(c))
    words.append(Float64(d))
    return words^


# TOMBSTONE-NOTE (audit lane AMISC, wave 6): `_kit_copy` was a second copy of the kit's PACK copy (one body per
# operation): its test `device >= 0 and store < 0 and borrowed == 0` is `DKit._has_host`'s negation, its two branches
# (one download straight into `dst`, `on_device` cleared; else one memcpy from `kit.at(a)`) and its empty-matrix
# return are `DKit.copy_out`'s (core/decomp_kit_run.mojo), word for word. Its three callers call
# `kit.copy_out` now. Recoverable at the parent of this commit.


def _kit_take(mut kit: DKit, a: Int) raises -> List[Float32]:
    # The old PACK's store (bindings/decomp_kit_native_door.mojo `decomp_kit_out_shape`, f2ed0dbf1e): unfilled,
    # since `copy_out` writes all size(a) words (one download or one memcpy; nothing for size 0). A zero fill
    # here was one more write pass over every fitted block per fit (fb12-rows removed it from the old PACK).
    var words = List[Float32](unsafe_uninit_length=kit.size(a))
    if len(words) > 0:
        kit.copy_out(a, Int(words.unsafe_ptr()))
    return words^


def _kit_slot_out(call: _Call, mut kit: DKit, a: Int, word: Int) raises:
    """Matrix `a` into the hand-off slot whose address word is `word` (lane w1042): the kit's one download, which writes a
    slot device to device (x_decomp/resident.mojo `dev_download_run`); a matrix a host step made goes up once, counted.
    A matrix with words on both sides is copied on the device: its device words stand until a host write (`wrote_host`)."""
    var count = kit.size(a)
    if count < 1:
        return
    if kit.matrices[a].device >= 0:
        kit.dev_download(kit.matrices[a].device, word, count)
    else:
        member_handoff_write_view(call[].route, member_word_view(word, kit.nrows(a), kit.ncols(a)), kit.at(a))


def _kit_out(call: _Call, mut kit: DKit, a: Int, estimator: String) raises:
    """Matrix `a` into the caller's buffer or hand-off slot; a fit's own code asked with no dst (`_holds_fit_output`: a
    composition's step) into the caller's result list, or into the slot this fit makes (MEMBER_FIT_OUTPUT_SLOT)."""
    var made = MemberMadeSlot(call, kit.nrows(a), kit.ncols(a))
    if made.asked:
        if made.slot.given():
            _kit_slot_out(call, kit, a, made.word())
        made.answer(call)
        return
    if _holds_fit_output(call):
        var rows = kit.nrows(a)
        var cols = kit.ncols(a)
        var words = List[UInt8](unsafe_uninit_length=rows * cols * 4)  # every word copied below
        kit.copy_out(a, Int(words.unsafe_ptr()))
        dense_f32_result_take(call[].result_sink, rows, cols, words^)
        return
    _dense(call[].dst, "the output buffer", estimator)
    if call[].dst.rows != kit.nrows(a) or call[].dst.cols != kit.ncols(a):
        raise Error("ValueError: the output buffer holds " + String(kit.ncols(a)) + " values per row of X")
    if call[].dst.data < 0:  # (a hand-off slot's address word: `MemberHandedDst`)
        _kit_slot_out(call, kit, a, call[].dst.data)
        return
    kit.copy_out(a, call[].dst.data)


def _kit_operand(slot: _Slot, call: _Call, mut kit: DKit, k: Int, rows: Int, cols: Int) raises -> Int:
    """Fitted block k: its device copy kept in the pool (uploaded at the
    first query, the door's `decomp_door_resident_input`) on a resident
    image, else the host words borrowed."""
    if kit.resident:
        var handle = _rp_pool(slot, call, k, rows * cols)
        if handle >= 0:
            return kit.add_resident(_address(slot, k), handle, rows, cols)
    return kit.borrow(_address(slot, k), rows, cols)


def _kit_gram(slot: _Slot, mut kit: DKit, wanted: Bool) -> Gram:
    # The door's `_gram`: the kept device Gram of components_, else -1.
    if not wanted or slot[].handles[_KIT_GRAM] < 0:
        return Gram(-1)
    return Gram(kit.add_device(slot[].handles[_KIT_GRAM], slot[].count, slot[].count))


def _kit_keep_gram(slot: _Slot, call: _Call, mut kit: DKit, gram: Gram) raises:
    # The door's `_keep_gram`: a Gram RUN left on the device is kept. A concurrent first keep on this state
    # kept one first (`_publish_handle`): ours goes back to this kit's ledger, freed by its close as before.
    if gram.computed < 0 or slot[].handles[_KIT_GRAM] >= 0 or not kit.resident:
        return
    if (call[].route.flags & XDECOMP_ROUTE_POOL) == 0:
        return
    var handle = kit.release_device(gram.computed)
    if handle >= 0 and _publish_handle(slot, _KIT_GRAM, handle, call[].route.entry) != handle:
        kit.allocations.append(handle)


@always_inline
def _count_given(word: Float64) -> Bool:
    """A dictionary-learning count word (n_components, transform_n_nonzero_coefs): NaN is None, any other value
    the caller's count as given (wave 4g; was: below 0 read as None)."""
    return word == word


def _encode(slot: _Slot, m: Int, kc: Int) raises -> EncodeWords:
    """bindings/dict_learning_native_unpack.mojo `_encode_words` from the
    coding words [1 .. 7]; the lars / omp budget defaults to
    int(min(max(m / 10, 1), kc)) for the input width m and kc atoms."""
    return _encode_at(_F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr())), m, kc)


def _encode_at(words: _F64P, m: Int, kc: Int) raises -> EncodeWords:
    """`_encode` over the coding words at `words` (the state's NEW words or a
    query's `call.params`, lane typed-core-L5 wave 4g)."""
    var index = Int(words[unsafe_offset=1])
    var count = 0
    if index == 2 or index == 3:
        count = dl_encode_budget(_count_given(words[unsafe_offset=2]), Int(words[unsafe_offset=2]) if _count_given(words[unsafe_offset=2]) else 0, m, kc)
    return EncodeWords(index, count, words[unsafe_offset=3], Int(words[unsafe_offset=4]), Int(words[unsafe_offset=5]), words[unsafe_offset=6] != 0.0, words[unsafe_offset=7] != 0.0)


def _kit_words(slot: _Slot, call: _Call) raises -> _F64P:
    """The settings a dictionary-learning (or, wave 4h, LocallyLinearEmbedding) query reads (wave 4g): the caller's
    current words in `call.params` when given (the public door reads the
    transform options per call, as the old door did: a set_params between
    calls takes effect with no import), else the state's NEW words. A given
    block has the kind's NEW word count."""
    if call[].param_count != 0:
        if call[].param_count != len(slot[].words) or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " query takes its kind's "
                        + String(len(slot[].words)) + " parameter words")
        return _F64P(unsafe_from_address=call[].params)
    return _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))


def _fit_kit_begin(slot: _Slot, call: _Call, estimator: String, rows_ok: Bool = False) raises:
    # `rows_ok`: the kind reads X through `_rows`, which refuses an index itself off the store route.
    if not rows_ok:
        _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    # New components replace the old: their device copies go first.
    _release(slot)
    slot[].clear()


def _kit_keep(slot: _Slot, mut kit: DKit, comps: Int, mean: Int, var scalars: List[Float64]) raises:
    slot[].blocks.append(_kit_take(kit, comps))
    if mean >= 0:
        slot[].blocks.append(_kit_take(kit, mean))
    slot[].count = kit.nrows(comps)
    slot[].features = kit.ncols(comps)
    slot[].scalars = scalars^
    slot[].fitted = True


def _inline_start_slots(source: MutPointer[Float64, MutUntrackedOrigin], first: Int, heads: Int) -> Int:
    """The words the SCHEMA FORM's given start matrices take after the fixed words (lane parity-main G04): the
    `heads` matrix_words headers from word `first`, 3 apart, each [given, rows, cols]; a given one (given 1.0, the
    schema's `_array_pack`) packs its rows x cols float32 values two per word after the fixed words, in header
    order (core/cluster_member_words.mojo `member_words_append_f32`). The Python door's form holds an ADDRESS in the
    given word (never 1.0) and packs nothing after. Once per NEW."""
    var slots = 0
    for h in range(heads):  # driver-loop: over the class's start headers (one or two)
        var at = first + 3 * h
        if source[unsafe_offset=at] == 1.0:
            slots += member_words_f32_slots(Int(source[unsafe_offset=at + 1]) * Int(source[unsafe_offset=at + 2]))
    return slots


def _start_address(slot: _Slot, at: Int, base: Int, first: Int) -> Int:
    """The host address of the caller-given start matrix whose header is words [at, at + 3), 0 when none (lane
    parity-main G04, origin/main's w_init / code_init / dict_init / U_init / V_init): the Python door's form holds
    the admitted float32 matrix's address in word `at` (the plan pins it); the schema form (given 1.0) holds its
    values in the state's own words after the `base` fixed words and after those of the given starts whose
    headers (from `first`, 3 apart) come before `at` (`_inline_start_slots`). The words are the state's
    parameters, never changed by a fit (`clear` keeps them): the address stays valid through the fit. Once per
    fit."""
    var given = slot[].words[at]
    if given == 0.0:
        return 0
    if given != 1.0:
        return Int(given)
    var word = base
    var head = first
    while head < at:  # driver-loop: over the starts packed before this one (at most one)
        if slot[].words[head] == 1.0:
            word += member_words_f32_slots(Int(slot[].words[head + 1]) * Int(slot[].words[head + 2]))
        head += 3
    return Int(slot[].words.unsafe_ptr()) + 8 * word


def _kit_start(slot: _Slot, mut kit: DKit, at: Int, base: Int, first: Int) raises -> Int:
    """A caller-given start matrix (words [at, at + 3): the address the plan
    pins or the schema form's given 1.0 (`_start_address`), rows, columns),
    borrowed into the kit as the door's `_matrix` borrows it; -1 when none
    (lane mf-nbr6). The RUN copies it before writing (`kit.copy_host`), so
    the pinned words are never changed."""
    var address = _start_address(slot, at, base, first)
    if address == 0:
        return -1
    return kit.borrow(address, Int(slot[].words[at + 1]), Int(slot[].words[at + 2]))


def _fit_dl(slot: _Slot, call: _Call) raises:
    """bindings/dict_learning_native_pack.mojo `dictionary_learning_fit` /
    `minibatch_dictionary_fit` over the borrowed X, with the caller's
    code_init / dict_init when given (`_kit_start`; a callback is refused at
    admission in the door's words). fit_output TRANSFORM: the
    DictionaryLearning fit's own code (split by sign when asked), the
    mini-batch fit's encode of X, as the doors' fit_transform."""
    var estimator = _name(slot)
    _fit_kit_begin(slot, call, estimator, True)
    var kind = slot[].kind()
    var project = call[].fit_output == MEMBER_OP_TRANSFORM
    var held = _rows(call, estimator)
    var n = held.n
    var m = held.d
    var kit = _kit(call)
    try:
        var x = _kit_x(kit, held)
        var nc = dl_fit_components(m, _count_given(slot[].words[8]), Int(slot[].words[8]) if _count_given(slot[].words[8]) else 0)
        var d = -1
        var code = -1
        var scalars = List[Float64]()
        # MiniBatchDictionaryLearning's inner statistics and resample count, kept for partial_fit (lane w520-s3)
        var stats_a = List[Float32]()
        var stats_b = List[Float32]()
        var stats_counter = 0
        if kind == XDECOMP_KIND_DL:
            var words = DictWords(nc, slot[].words[9], Int(slot[].words[10]), slot[].words[11], Int(slot[].words[12]),
                                  Int(slot[].words[13]), slot[].words[14] != 0.0, slot[].words[15] != 0.0,
                                  Int(slot[].words[16]))
            var ci = _kit_start(slot, kit, XDECOMP_DL_INIT_WORD, XDECOMP_DL_PARAM_COUNT, XDECOMP_DL_INIT_WORD)
            var di = _kit_start(slot, kit, XDECOMP_DL_INIT_WORD + 3, XDECOMP_DL_PARAM_COUNT, XDECOMP_DL_INIT_WORD)
            # (a negative dst: a hand-off slot, or the one this fit makes: lane w1042)
            var fit = dl_dict_learning(kit, x, words, ci, di, project and call[].dst.data < 0)
            d = fit.d
            if project:
                code = dl_split_sign(kit, fit.code) if dl_fit_split(project, slot[].words[7] != 0.0) else fit.code
            scalars = _four(kit.nrows(d), m, fit.done, 0)
            for k in range(len(fit.errors)):  # driver-loop: over the fit's recorded errors (model structure)
                scalars.append(fit.errors[k])
        else:
            var plan = dl_batch_plan(Int(slot[].words[9]), n)
            var per_pass = plan.per_pass
            var mb = MiniBatchWords(plan.batch, Int(slot[].words[10]), slot[].words[11] != 0.0,
                                    Int(slot[].words[12] * Float64(per_pass)), Int(slot[].words[13]),
                                    Int(slot[].words[14]), Int(slot[].words[15]), slot[].words[16] != 0.0,
                                    slot[].words[17] != 0.0, slot[].words[18], slot[].words[19])
            var fit = dl_minibatch_fit_stats(kit, x, nc, _kit_start(slot, kit, XDECOMP_MBDL_INIT_WORD,
                                                                    XDECOMP_MBDL_PARAM_COUNT, XDECOMP_MBDL_INIT_WORD),
                                             mb, True)
            d = fit.d
            var steps = fit.steps
            stats_a = _kit_take(kit, fit.a)
            stats_b = _kit_take(kit, fit.b)
            stats_counter = fit.counter
            if project:
                var gram = Gram(-1)
                code = dl_encode_run(kit, x, d, _encode(slot, m, nc), gram)
            scalars = _four(kit.nrows(d), m, dl_minibatch_iters(steps, per_pass), steps)
        _kit_keep(slot, kit, d, -1, scalars^)
        slot[].mb_a = stats_a^
        slot[].mb_b = stats_b^
        slot[].mb_counter = stats_counter
        if kind == XDECOMP_KIND_MBDL:
            # lane w520-s3a: the resample count rides as scalars word 4, so a saved model keeps it (`_export_kit`)
            slot[].scalars.append(Float64(stats_counter))
        if project:
            _kit_out(call, kit, code, estimator)
    finally:
        kit.close()
        seq_rows_close(call, held)


def _partial_mbdl(slot: _Slot, call: _Call) raises:
    """`MiniBatchDictionaryLearning.partial_fit(X)` (lane w520-s3, 2026-12-20; scikit-learn's `partial_fit`): ONE
    mini-batch step over the whole of X in order, at step n_steps_, from this state's dictionary and inner
    statistics (x_decomp/dict_learning_run.mojo `dl_minibatch_partial`: the fit's step statements). An unfitted state
    starts as a fit does (dict_init, else the SVD of X: `dl_minibatch_start`) with zero statistics and n_steps_ 0; a
    fitted one continues from its fit's, last partial_fit's or saved statistics. The state keeps
    the new dictionary, statistics and resample count; n_steps_ grows by one, n_iter_ is the last fit's (0 before
    one). X must have the fitted width. No X copy beyond the kit's; once per call."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    var held = _rows(call, estimator)
    var n = held.n
    var m = held.d
    if slot[].fitted and m != slot[].features:
        seq_rows_close(call, held)
        raise Error("ValueError: X has " + String(m) + " features, but " + estimator + " is expecting "
                    + String(slot[].features) + " features as input.")
    var kit = _kit(call)
    try:
        var x = _kit_x(kit, held)
        var mb = MiniBatchWords(n, Int(slot[].words[10]), False, 1, Int(slot[].words[13]), Int(slot[].words[14]),
                                Int(slot[].words[15]), slot[].words[16] != 0.0, slot[].words[17] != 0.0,
                                slot[].words[18], slot[].words[19])
        var nc = 0
        var d = -1
        var a = -1
        var b = -1
        var steps = 0
        var iters = 0
        var counter = 0
        if slot[].fitted:
            nc = slot[].count
            d = kit.borrow(_address(slot, 0), nc, m)
            steps = Int(slot[].scalars[3])
            iters = Int(slot[].scalars[2])
            if len(slot[].mb_a) == nc * nc and len(slot[].mb_b) == m * nc:
                a = kit.borrow(Int(slot[].mb_a.unsafe_ptr()), nc, nc)
                b = kit.borrow(Int(slot[].mb_b.unsafe_ptr()), m, nc)
                counter = slot[].mb_counter
            else:
                a = kit.zeros(nc, nc)
                b = kit.zeros(m, nc)
        else:
            nc = dl_fit_components(m, _count_given(slot[].words[8]),
                                   Int(slot[].words[8]) if _count_given(slot[].words[8]) else 0)
            d = dl_minibatch_start(kit, x, nc, _kit_start(slot, kit, XDECOMP_MBDL_INIT_WORD, XDECOMP_MBDL_PARAM_COUNT,
                                                          XDECOMP_MBDL_INIT_WORD))
            a = kit.zeros(nc, nc)
            b = kit.zeros(m, nc)
        var fit = dl_minibatch_partial(kit, x, d, a, b, counter, steps, mb)
        var stats_a = _kit_take(kit, fit.a)
        var stats_b = _kit_take(kit, fit.b)
        # The new dictionary replaces the old: its device copies go first (as a fit's `_fit_kit_begin`), after the
        # step read the old words (the kit copied them to its own host stores).
        _release(slot)
        slot[].clear()
        _kit_keep(slot, kit, fit.d, -1, _four(nc, m, iters, steps + 1))
        slot[].mb_a = stats_a^
        slot[].mb_b = stats_b^
        slot[].mb_counter = fit.counter
        slot[].scalars.append(Float64(fit.counter))  # lane w520-s3a: scalars word 4, saved with the model
    finally:
        kit.close()
        seq_rows_close(call, held)


def _coder_inline(count: Int, given: Float64, rows: Float64, cols: Float64) -> Bool:
    """SparseCoder's dictionary packed INLINE (lane fam2-e, 2026-12-06): the schema's `matrix_words` pack of a
    construction by name (core/member_schema.mojo `_array_pack`: the C library and the Mojo API), word [8] 1 (given),
    [9] rows, [10] cols, then the rows x cols float32 elements two per word from word 11 (core/cluster_member_words.mojo
    `member_words_append_f32`). The Python door's form holds the admitted matrix's ADDRESS in [8] and exactly eleven
    words, so the two never meet. Once per construction."""
    if given != 1.0 or rows < 1.0 or cols < 1.0:
        return False
    return count == XDECOMP_CODER_PARAM_COUNT + member_words_f32_slots(Int(rows) * Int(cols))


def _fit_coder(slot: _Slot, call: _Call) raises:
    """bindings/dict_learning_native_pack.mojo `sparse_coder` fit: the
    dictionary (the admitted float32 parameter the plan pins, words [8 ..
    10]) checked against X's width and kept as components_."""
    var estimator = _name(slot)
    var rows = Int(slot[].words[9])
    var cols = Int(slot[].words[10])
    if (call[].flags & XDECOMP_CODER_LENT) != 0:
        # The lent dictionary (wave 4h): no X read, no copy; the caller made the width check and pins the words.
        if call[].fit_output != 0:
            member_unsupported(estimator, call[].fit_output)
        _release(slot)
        slot[].clear()
        slot[].count = rows
        slot[].features = cols
        slot[].scalars = _four(rows, cols, 0, 0)
        slot[].fitted = True
        return
    _fit_kit_begin(slot, call, estimator, True)
    _mani_whole(call, estimator)  # the fit reads X's width only; its fit_transform reads the rows (`_query_kit`)
    dl_coder_check_width(rows, cols, call[].x.rows, call[].x.cols)
    var words = List[Float32](length=rows * cols, fill=Float32(0))
    if rows * cols > 0:
        if len(slot[].words) > XDECOMP_CODER_PARAM_COUNT:
            # the dictionary packed INLINE after the eleven words (`_coder_inline`: a construction by name)
            words = member_words_take_f32(Int(slot[].words.unsafe_ptr()), XDECOMP_CODER_PARAM_COUNT, rows * cols)
        else:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=Int(slot[].words[8])),
                          count=rows * cols)
    slot[].blocks.append(words^)
    slot[].count = rows
    slot[].features = cols
    slot[].scalars = _four(rows, cols, 0, 0)
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _query_kit(slot, call, False)


def _fit_spca(slot: _Slot, call: _Call) raises:
    """bindings/dict_learning_native_pack.mojo `sparse_pca_fit` over the
    borrowed X, with the caller's V_init / U_init when given (`_kit_start`,
    SparsePCA only); fit_output TRANSFORM = its fit_transform's ridge
    projection."""
    var estimator = _name(slot)
    _fit_kit_begin(slot, call, estimator, True)
    var minibatch = slot[].kind() == XDECOMP_KIND_MBSPCA
    var project = call[].fit_output == MEMBER_OP_TRANSFORM
    var held = _rows(call, estimator)
    var n = held.n
    var m = held.d
    var kit = _kit(call)
    try:
        var x = _kit_x(kit, held)
        var nc = dl_fit_components(m, _count_given(slot[].words[1]), Int(slot[].words[1]) if _count_given(slot[].words[1]) else 0)
        var dict_words = DictWords(nc, 0.0, 0, 0.0, 0, 0, False, False, 0)
        var mb = MiniBatchWords(1, 0, False, 0, -1, 0, 0, False, False, 0.0, 0.0)
        var encode = EncodeWords(0, 0, 1.0, 0, 0, False, False)
        var per_pass = 1
        var ridge = Float32(0.0)
        var vi = -1
        var ui = -1
        if not minibatch:
            vi = _kit_start(slot, kit, XDECOMP_SPCA_INIT_WORD, XDECOMP_SPCA_PARAM_COUNT, XDECOMP_SPCA_INIT_WORD)
            ui = _kit_start(slot, kit, XDECOMP_SPCA_INIT_WORD + 3, XDECOMP_SPCA_PARAM_COUNT, XDECOMP_SPCA_INIT_WORD)
            dict_words = DictWords(nc, slot[].words[2], Int(slot[].words[3]), slot[].words[4], Int(slot[].words[5]),
                                   Int(slot[].words[6]), False, False, 1000)
            if project:
                ridge = Float32(slot[].words[7])
        else:
            # The fit runs on X^T: its rows are the m features.
            var plan = dl_batch_plan(Int(slot[].words[3]), m)
            per_pass = plan.per_pass
            mb = MiniBatchWords(plan.batch, Int(slot[].words[4]), slot[].words[5] != 0.0,
                                Int(slot[].words[6] * Float64(per_pass)), Int(slot[].words[7]), Int(slot[].words[8]),
                                1000, False, False, slot[].words[2], slot[].words[9])
            encode = EncodeWords(0, 0, slot[].words[2], 1000, 0, False, False)
            if project:
                ridge = Float32(slot[].words[10])
        var fit = dl_spca_fit_run(kit, x, vi, ui, minibatch, dict_words, mb, encode, project, ridge)
        var iterations = dl_minibatch_iters(fit.steps, per_pass) if minibatch else fit.done
        var scalars = _four(kit.nrows(fit.comps), m, iterations, fit.steps)
        for k in range(len(fit.errors)):  # driver-loop: over the fit's recorded errors (model structure)
            scalars.append(fit.errors[k])
        _kit_keep(slot, kit, fit.comps, fit.mean, scalars^)
        if project:
            _kit_out(call, kit, fit.projected, estimator)
    finally:
        kit.close()
        seq_rows_close(call, held)


def _query_kit(slot: _Slot, call: _Call, inverse: Bool) raises:
    """The doors' transform / inverse_transform (`coding_transform`,
    `sparse_coder`, `sparse_pca_transform`) over the kept operands."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _dense(call[].x, "X", estimator)
    var settings = _kit_words(slot, call)
    var held = _rows(call, estimator)
    var kind = slot[].kind()
    var kit = _kit(call)
    try:
        var x = _kit_x(kit, held)
        var out = -1
        # kinds 9 .. 13 reach here: one compare for the dictionary learners (was two, `_is_spca`), two otherwise
        if kind >= XDECOMP_KIND_CODER:
            if kind == XDECOMP_KIND_CODER:
                out = _query_coder(slot, call, kit, x, settings, inverse)
            else:
                var comps = _kit_operand(slot, call, kit, 0, slot[].count, slot[].features)
                var mean = _kit_operand(slot, call, kit, 1, 1, slot[].features)
                if inverse:
                    out = dl_spca_inverse(kit, x, mean, comps)
                else:
                    var ridge = Float32(settings[unsafe_offset=7] if kind == XDECOMP_KIND_SPCA else settings[unsafe_offset=10])
                    var gram = _kit_gram(slot, kit, True)
                    out = dl_spca_project(kit, x, mean, comps, ridge, gram)
                    _kit_keep_gram(slot, call, kit, gram)
        else:
            var comps = _kit_operand(slot, call, kit, 0, slot[].count, slot[].features)
            if inverse:
                out = dl_inverse_run(kit, x, comps, settings[unsafe_offset=7] != 0.0)
            else:
                var words = _encode_at(settings, call[].x.cols, slot[].count)
                var gram = _kit_gram(slot, kit, dl_needs_gram(words))
                out = dl_encode_run(kit, x, comps, words, gram)
                _kit_keep_gram(slot, call, kit, gram)
        _kit_out(call, kit, out, estimator)
    finally:
        kit.close()
        seq_rows_close(call, held)


def _query_coder(slot: _Slot, call: _Call, mut kit: DKit, x: Int, settings: _F64P, inverse: Bool) raises -> Int:
    """bindings/dict_learning_native_pack.mojo `sparse_coder` transform / inverse_transform (wave 4h). With
    XDECOMP_CODER_LENT the dictionary of this call (`call.y`) is borrowed in place and its Gram made per call, as
    the old door did for a dictionary it could not keep; else the state's components_ (lent at FIT or its own),
    its device copy and Gram kept across queries, as the old door's resident record for a frozen owning Array."""
    var lent = (call[].flags & XDECOMP_CODER_LENT) != 0
    var d = -1
    if lent:
        _dense(call[].y, "the lent dictionary", _name(slot))
        d = kit.borrow(call[].y.data, call[].y.rows, call[].y.cols)
    else:
        var at = _kit_block_at(slot, 0)
        if kit.resident:
            var handle = _rp_pool(slot, call, 0, slot[].count * slot[].features)
            if handle >= 0:
                d = kit.add_resident(at, handle, slot[].count, slot[].features)
        if d < 0:
            d = kit.borrow(at, slot[].count, slot[].features)
    if inverse:
        return dl_inverse_run(kit, x, d, settings[unsafe_offset=7] != 0.0)
    var words = _encode_at(settings, call[].x.cols, kit.nrows(d))
    if lent:
        var no_gram = Gram(-1)  # a place: dl_encode_run takes its Gram `mut` (two Ints, as before)
        return dl_encode_run(kit, x, d, words, no_gram)
    var gram = _kit_gram(slot, kit, dl_needs_gram(words))
    var out = dl_encode_run(kit, x, d, words, gram)
    _kit_keep_gram(slot, call, kit, gram)
    return out


def _export_kit(slot: _Slot, call: _Call) raises:
    var spca = _is_spca(slot[].kind())
    var last = 2 if spca else 1
    # lane w520-s3a: a MiniBatchDictionaryLearning state with its inner statistics saves them (blocks 2 and 3: A, nc x
    # nc, and B, m x nc; the resample count is scalars word 4), so partial_fit after a load continues as scikit-learn's
    # pickled model does; a file saved before holds blocks 0 and 1 only and loads with zero statistics
    var nc = slot[].count
    var m = slot[].features
    var stats = (slot[].kind() == XDECOMP_KIND_MBDL and len(slot[].mb_a) == nc * nc and len(slot[].mb_b) == m * nc
                 and nc > 0)
    if stats:
        last = 3
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > last:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else XDECOMP_BLOCK_COMPONENTS + block - 1
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == XDECOMP_BLOCK_COMPONENTS:
        call[].dst = MemberMatrix(_kit_block_at(slot, 0), slot[].count, slot[].features)
    elif spca and block == XDECOMP_BLOCK_COMPONENTS + 1:
        call[].dst = MemberMatrix(_address(slot, 1), 1, slot[].features)
    elif stats and block == XDECOMP_BLOCK_COMPONENTS + 1:
        call[].dst = MemberMatrix(Int(slot[].mb_a.unsafe_ptr()), nc, nc)
    elif stats and block == XDECOMP_BLOCK_COMPONENTS + 2:
        call[].dst = MemberMatrix(Int(slot[].mb_b.unsafe_ptr()), m, nc)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = last + 1


def _import_kit(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    var parts = 2 if _is_spca(slot[].kind()) else 1
    var block = call[].block
    if slot[].fitted or len(slot[].blocks) != parts:
        slot[].clear()
        for _ in range(parts):  # driver-loop: the fitted blocks
            slot[].blocks.append(List[Float32]())
    if block == MEMBER_BLOCK_SCALARS:
        var count = call[].x.rows * call[].x.cols
        if not call[].x.dense_host(MEMBER_F64) or count < 4:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is four or more host float64 words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=count, fill=0.0)
        for index in range(count):  # driver-loop: the fitted scalars and errors
            slot[].scalars[index] = source[unsafe_offset=index]
    elif block >= XDECOMP_BLOCK_COMPONENTS and block < XDECOMP_BLOCK_COMPONENTS + parts:
        var size = call[].x.rows * call[].x.cols
        var words = List[Float32](length=size, fill=0.0)
        if size > 0:
            _dense(call[].x, "a fitted block", estimator)
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=size)
        slot[].blocks[block - XDECOMP_BLOCK_COMPONENTS] = words^
    elif slot[].kind() == XDECOMP_KIND_MBDL and (block == XDECOMP_BLOCK_COMPONENTS + 1
                                                  or block == XDECOMP_BLOCK_COMPONENTS + 2):
        # lane w520-s3a: MiniBatchDictionaryLearning's saved inner statistics (A, then B: `_export_kit`)
        var size = call[].x.rows * call[].x.cols
        var words = List[Float32](length=size, fill=0.0)
        if size > 0:
            _dense(call[].x, "a fitted block", estimator)
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=size)
        if block == XDECOMP_BLOCK_COMPONENTS + 1:
            slot[].mb_a = words^
        else:
            slot[].mb_b = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) < 4:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its scalars block")
    var nc = Int(slot[].scalars[0])
    var d = Int(slot[].scalars[1])
    if nc < 1 or d < 1 or len(slot[].blocks[0]) != nc * d or (parts == 2 and len(slot[].blocks[1]) != d):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs every fitted block, of the fitted sizes")
    slot[].count = nc
    slot[].features = d
    slot[].fitted = True
    if slot[].kind() == XDECOMP_KIND_MBDL:
        # lane w520-s3a: the saved statistics kept only whole and of the fitted sizes (a file saved before has none:
        # zero statistics at the next partial_fit, as before); the resample count is scalars word 4
        if len(slot[].mb_a) != nc * nc or len(slot[].mb_b) != d * nc:
            slot[].mb_a = List[Float32]()
            slot[].mb_b = List[Float32]()
            slot[].mb_counter = 0
        else:
            slot[].mb_counter = Int(slot[].scalars[4]) if len(slot[].scalars) > 4 else 0


def _kit_width(words: MutPointer[Float64, MutUntrackedOrigin], asked: Int, features: Int,
               fitted: Int) raises -> Int:
    """transform: the atoms (n_components, n_features when None; the
    dictionary's rows for SparseCoder), twice that with split_sign;
    inverse_transform: n_features."""
    var kind = Int(words[unsafe_offset=0])
    if asked == MEMBER_OP_INVERSE_TRANSFORM:
        return features
    if asked != MEMBER_OP_TRANSFORM:
        member_unsupported(_kind_name(kind), asked)
    if _is_spca(kind):
        if fitted >= 0:
            return fitted
        return Int(words[unsafe_offset=1]) if words[unsafe_offset=1] >= 0.0 else features
    var atoms = fitted
    if atoms < 0:
        if kind == XDECOMP_KIND_CODER:
            atoms = Int(words[unsafe_offset=9])
        else:
            atoms = Int(words[unsafe_offset=8]) if words[unsafe_offset=8] >= 0.0 else features
    return 2 * atoms if words[unsafe_offset=7] != 0.0 else atoms


# ---------------------------------------------------------------- BernoulliRBM (lane w743; x_decomp/rbm_run.mojo)


def _fit_rbm(slot: _Slot, call: _Call, partial: Bool) raises:
    """`fit` (`fit_output` TRANSFORM: also the hidden probabilities of X) and `partial_fit`, one step over every row of
    X from the fitted model, or from a fresh one before any fit. The new model replaces the old after the run read
    it: a run that fails leaves the state as it was."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    var outputs = call[].fit_output == MEMBER_OP_TRANSFORM and not partial
    if call[].fit_output != 0 and not outputs:
        member_unsupported(estimator, call[].fit_output)
    var goes_on = partial and slot[].fitted
    if goes_on:
        _rbm_width(slot, call[].x.cols, estimator)
    var words = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var k = slot[].count if goes_on else Int(words[unsafe_offset=1])
    var batch = Int(slot[].scalars[3]) if goes_on else Int(words[unsafe_offset=3])
    var seed = Int(words[unsafe_offset=5])
    var held = _rows(call, estimator)
    var d = held.d
    var kit = _kit(call)
    try:
        var x = _kit_x(kit, held)
        var model: RbmModel
        if goes_on:
            model = RbmModel(kit.borrow(_address(slot, 0), k, d), kit.borrow(_address(slot, 1), 1, k),
                             kit.borrow(_address(slot, 2), 1, d), kit.borrow(_address(slot, 3), batch, k),
                             Int(slot[].scalars[2]))
        else:
            model = rbm_start(kit, k, d, batch, seed)
        model = rbm_train(kit, x, model, 1 if partial else Int(words[unsafe_offset=4]), partial, words[unsafe_offset=2], seed)
        if outputs:
            _kit_out(call, kit, rbm_hidden(kit, x, model.weights, model.hidden), estimator)
        var weights = _kit_take(kit, model.weights)
        var hidden = _kit_take(kit, model.hidden)
        var visible = _kit_take(kit, model.visible)
        var chain = _kit_take(kit, model.chain)
        _release(slot)
        slot[].clear()
        slot[].blocks.append(weights^)
        slot[].blocks.append(hidden^)
        slot[].blocks.append(visible^)
        slot[].blocks.append(chain^)
        slot[].scalars = _four(k, d, model.steps, batch)
        slot[].count = k
        slot[].features = d
        slot[].fitted = True
    finally:
        kit.close()
        seq_rows_close(call, held)


def _rbm_width(slot: _Slot, width: Int, estimator: String) raises:
    if width != slot[].features:
        raise Error("ValueError: X has " + String(width) + " features, but " + estimator + " is expecting "
                    + String(slot[].features) + " features as input.")


def _query_rbm(slot: _Slot, call: _Call, operation: Int) raises:
    """transform (rows x n_components), score_samples (rows x 1) and gibbs (PREDICT's query: rows x n_features_in_
    booleans kept as export block XDECOMP_BLOCK_RBM_DRAWN), over the fitted operands kept on the device. A gibbs call
    takes the next step's draws."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    var query = (call[].flags & MEMBER_FAMILY_QUERY) != 0
    var gibbs = query and operation == MEMBER_OP_PREDICT and call[].block == XDECOMP_RBM_QUERY_GIBBS
    if operation == MEMBER_OP_PREDICT and not query:
        member_unsupported(estimator, operation)
    if query and not gibbs:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no query " + String(call[].block))
    _dense(call[].x, "X", estimator)
    _rbm_width(slot, call[].x.cols, estimator)
    var k = slot[].count
    var d = slot[].features
    var seed = Int(slot[].words[5])
    var held = _rows(call, estimator)
    var kit = _kit(call)
    try:
        var x = _kit_x(kit, held)
        var weights = _kit_operand(slot, call, kit, 0, k, d)
        var hidden = _kit_operand(slot, call, kit, 1, 1, k)
        if operation == MEMBER_OP_SCORE_SAMPLES:
            var visible = _kit_operand(slot, call, kit, 2, 1, d)
            _kit_out(call, kit, rbm_pseudo_likelihood(kit, x, weights, hidden, visible, seed), estimator)
        elif gibbs:
            var step = Int(slot[].scalars[2])
            slot[].scalars[2] = Float64(step + 1)
            var visible = _kit_operand(slot, call, kit, 2, 1, d)
            var rows = kit.nrows(x)
            var answer = rbm_gibbs(kit, x, weights, hidden, visible, seed, step)
            slot[].drawn_rows = -1
            slot[].drawn = List[UInt8](length=4 * rbm_gibbs_words(rows, d), fill=UInt8(0))
            kit.copy_out(answer, Int(slot[].drawn.unsafe_ptr()))
            slot[].drawn_rows = rows
        else:
            _kit_out(call, kit, rbm_hidden(kit, x, weights, hidden), estimator)
    finally:
        kit.close()
        seq_rows_close(call, held)


def _export_rbm(slot: _Slot, call: _Call) raises:
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > _RBM_BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else XDECOMP_BLOCK_COMPONENTS + block - 1
    var k = slot[].count
    var d = slot[].features
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == XDECOMP_BLOCK_RBM_DRAWN and slot[].drawn_rows >= 0:
        call[].dst = MemberMatrix(Int(slot[].drawn.unsafe_ptr()), slot[].drawn_rows, d, MEMBER_U8)
    elif block == XDECOMP_BLOCK_COMPONENTS:
        call[].dst = MemberMatrix(_address(slot, 0), k, d)
    elif block == XDECOMP_BLOCK_COMPONENTS + 1:
        call[].dst = MemberMatrix(_address(slot, 1), 1, k)
    elif block == XDECOMP_BLOCK_COMPONENTS + 2:
        call[].dst = MemberMatrix(_address(slot, 2), 1, d)
    elif block == XDECOMP_BLOCK_COMPONENTS + 3:
        call[].dst = MemberMatrix(_address(slot, 3), Int(slot[].scalars[3]), k)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _RBM_BLOCKS + 1


def _import_rbm(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    var block = call[].block
    if slot[].fitted or len(slot[].blocks) != _RBM_BLOCKS:
        slot[].clear()
        for _ in range(_RBM_BLOCKS):  # driver-loop: the fitted blocks
            slot[].blocks.append(List[Float32]())
    if block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 4:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is four host float64 words")
        var source = _F64P(unsafe_from_address=call[].x.data)
        slot[].scalars = [source[unsafe_offset=0], source[unsafe_offset=1], source[unsafe_offset=2], source[unsafe_offset=3]]
    elif block >= XDECOMP_BLOCK_COMPONENTS and block < XDECOMP_BLOCK_COMPONENTS + _RBM_BLOCKS:
        slot[].blocks[block - XDECOMP_BLOCK_COMPONENTS] = _nmf_block_taken(slot, call)
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != 4:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its scalars block")
    var k = Int(slot[].scalars[0])
    var d = Int(slot[].scalars[1])
    var batch = Int(slot[].scalars[3])
    if (k < 1 or d < 1 or batch < 1 or slot[].scalars[2] < 0.0 or len(slot[].blocks[0]) != k * d
            or len(slot[].blocks[1]) != k or len(slot[].blocks[2]) != d or len(slot[].blocks[3]) != batch * k):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs every fitted block, of the fitted sizes")
    slot[].count = k
    slot[].features = d
    slot[].fitted = True


# ---------------------------------------------------------------- EllipticEnvelope
# Kind 14: bindings/mcd_native_door.mojo `mcd_fit` / `mcd_operation` over
# the kit (core/mcd_run.mojo). Blocks after the scalars [n_features_in_,
# training rows, offset_]: 1 location_ (1 x p), 2 _precision (p x p), 3
# raw_location_, 4 raw_covariance_, 5 covariance_, 6 dist_ (1 x n), 7
# raw_support_, 8 support_ (1 x n, 0 / 1 words). An imported state needs
# only 1 and 2 (what the queries read). location_ and _precision stay on the
# device across queries (pool ids handles[0], [1]), as the door's record.

comptime _MCD_BLOCKS = 8
#: `mahalanobis(X)` as a schema SCORE_SAMPLES query (lane P3-M-XDEC; core/schema/xdecomp.json MinCovDet /
#: EllipticEnvelope): the public door's XDECOMP_MCD_MAHALANOBIS flag named by its query.
comptime _MCD_QUERY_MAHALANOBIS = 2


def _mcd_labels(call: _Call, mut kit: DKit, chosen: Int, rows: Int, estimator: String) raises:
    # The door's `_labels_pack`: the +1 / -1 float32 words as int32 labels. In a hand-off slot of int32 words (lane w1433;
    # `MemberHandedDst.open_codes`) they are made where the matrix lies: its words in a slot of this call's own, then 1
    # where a word is above 0, else -1, by the store's one reader of scores (XP_DEV_LABELS). One copy, one launch.
    if not call[].dst.dense_host(MEMBER_I32) or call[].dst.rows != rows or call[].dst.cols != 1:
        raise Error("TypeError: a " + estimator + " member writes predict into a dense host int32 view, one per row")
    if chosen >= 0 and call[].dst.data < 0:
        var signs = MemberLeft(member_handoff_new(call[].route, rows, 1))
        _kit_slot_out(call, kit, chosen, member_x_word(signs.slot.view()))
        var marks: List[Int32] = [-1, 1]
        var at: List[Int] = [Int(marks.unsafe_ptr())]
        _ = xp_transport_call(signs.slot.store, XP_DEV_LABELS, at,
                              [signs.slot.slot, rows, 1, 1, 2, 1, fold_x_slot(call[].dst.data)])
        _ = len(marks)  # read through its address above
        _ = signs.slot.given()  # read by the launch above, which has been waited for
    elif chosen >= 0:
        decomp_f32_to_i32(kit.ptr(chosen), MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call[].dst.data),
                          rows)


def _fit_mcd(slot: _Slot, call: _Call) raises:
    """`mcd_fit` (envelope) over the borrowed X; fit_output PREDICT =
    fit_predict's labels over the fit's own distances. A raw state (words[4]
    -1) holds the raw estimate's blocks alone; of runs of rows, a location
    and a covariance a run, side by side."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_PREDICT:
        member_unsupported(estimator, call[].fit_output)
    _release(slot)
    slot[].clear()
    var n = seq_rows_count(call)
    var p = call[].x.cols
    # words[4]: EllipticEnvelope's contamination, in (0, 0.5]; 0 is MinCovDet (lane w3f3-f: no envelope, no offset_, as
    # the public door's `envelope` False); -1 its raw estimate alone (the function covariance.fast_mcd, the epochs of
    # signal/csp.mojo), of X or, the call's option word 0 above 0, of each of that many equal runs of X's rows
    var raw_only = slot[].words[4] < 0.0
    var runs = Int(_mcd_option(call, 0, 0.0)) if raw_only else 0
    if runs > 0:
        if n % runs != 0 or slot[].words[3] != 0.0:
            raise Error("mojolearn: internal error (please report it): a raw covariance of runs of rows takes equal runs, not centered ones")
        n = n // runs
    if n < 2:
        raise Error("Found array with " + String(n) + " sample(s) (shape=(" + String(n) + ", " + String(p)
                    + ")) while a minimum of 2 is required by MinCovDet.")
    var h: Int
    if (call[].flags & XDECOMP_MCD_SUPPORT_GIVEN) != 0:
        h = Int(slot[].words[1])  # the public door's h (its RUN `mcd_support_size`, Python's product where RUN cannot)
    else:
        h = min((n + p + 2) // 2, n) if slot[].words[1] < 0.0 else Int(slot[].words[1] * Float64(n))
    var held = _rows(call, estimator)
    var kit = _kit(call)
    try:
        var x = _kit_x(kit, held)
        var fit: McdFit
        if runs > 0:
            fit = mcd_raw_groups_run(kit, x, runs, h, Int(slot[].words[2]))
        else:
            fit = mcd_fit_run(kit, x, h, Int(slot[].words[2]), slot[].words[3] != 0.0, slot[].words[4] > 0.0,
                              slot[].words[4], raw_only)
        if raw_only:
            for _ in range(_MCD_BLOCKS + 1):  # driver-loop: the fitted blocks
                slot[].blocks.append(List[Float32]())
            slot[].blocks[2] = _kit_take(kit, fit.raw_loc)
            slot[].blocks[3] = _kit_take(kit, fit.raw_cov)
            if runs == 0:
                slot[].blocks[6] = _kit_take(kit, fit.raw_support)
                slot[].blocks[_MCD_BLOCKS] = _kit_take(kit, fit.raw_dist)
        else:
            slot[].blocks.append(_kit_take(kit, fit.loc))
            slot[].blocks.append(_kit_take(kit, fit.precision))
            slot[].blocks.append(_kit_take(kit, fit.raw_loc))
            slot[].blocks.append(_kit_take(kit, fit.raw_cov))
            slot[].blocks.append(_kit_take(kit, fit.cov))
            slot[].blocks.append(_kit_take(kit, fit.dist))
            slot[].blocks.append(_kit_take(kit, fit.raw_support))
            slot[].blocks.append(_kit_take(kit, fit.support))
            slot[].blocks.append(List[Float32]())  # (the raw distances: covariance.fast_mcd's answer, a raw fit's alone)
        if fit.thin:
            member_notice_add(slot[].mcd_told, MEMBER_NOTICE_MCD_RANK)
        if fit.rose > 0:
            member_notice_add(slot[].mcd_told, MEMBER_NOTICE_MCD_ROSE, Float64(fit.rose))
        var scalars = List[Float64](capacity=3)
        scalars.append(Float64(p))
        scalars.append(Float64(n))
        scalars.append(fit.offset)
        slot[].scalars = scalars^
        slot[].count = n
        slot[].features = p
        slot[].fitted = True
        if call[].fit_output == MEMBER_OP_PREDICT:
            _mcd_labels(call, kit, mcd_labels_run(kit, fit.dist, fit.offset), n, estimator)
    finally:
        kit.close()
        seq_rows_close(call, held)


def _mcd_retest(slot: _Slot, call: _Call) raises:
    """MEMBER_STATE_UNTESTED (the public door: location_ and _precision are the public arrays, writable views until
    a device route freezes them): the old door's per-call admission scan (`admit_x(..., name)`, the same parallel
    `host_all_finite_f32_strided`, its words), location_ first; an operand whose device copy the state keeps (the
    old door's frozen resident hit: no admission) is not scanned."""
    if (call[].flags & MEMBER_STATE_UNTESTED) == 0:
        return
    var p = slot[].features
    if slot[].handles[0] < 0:
        if not host_all_finite_f32_strided(_address(slot, 0), p * 4, 4, 1, p):
            raise Error("Input location_ contains NaN or infinity")
    if slot[].handles[1] < 0:
        if not host_all_finite_f32_strided(_address(slot, 1), p * 4, 4, p, p):
            raise Error("Input _precision contains NaN or infinity")


def _query_mcd(slot: _Slot, call: _Call, operation: Int) raises:
    """`mcd_operation`: predict (int32 +1 / -1), decision_function
    (-dist - offset_) or score_samples (-dist), one value per row; with
    XDECOMP_MCD_MAHALANOBIS on score_samples the distances themselves."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _dense(call[].x, "X", estimator)
    var held = _rows(call, estimator)
    var p = slot[].features
    var offset = slot[].scalars[2]
    if call[].param_count == 1 and call[].params:
        # THE CALL'S OFFSET: the public door read offset_ now, where the old door read it
        offset = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)[unsafe_offset=0]
    var kit = _kit(call)
    try:
        var x = _kit_x(kit, held)
        _mcd_retest(slot, call)
        var loc = _kit_operand(slot, call, kit, 0, 1, p)
        var precision = _kit_operand(slot, call, kit, 1, p, p)
        var d = mcd_mahal(kit, x, loc, precision)
        if operation == MEMBER_OP_PREDICT:
            _mcd_labels(call, kit, mcd_labels_run(kit, d, offset), kit.nrows(d), estimator)
            return
        if (call[].flags & XDECOMP_MCD_MAHALANOBIS) != 0:
            _kit_out(call, kit, d, estimator)
            return
        var negated = kit.ew(DK_SCALE, d, scalar=-1.0)
        if operation == MEMBER_OP_DECISION:
            _kit_out(call, kit, kit.ew(DK_ADDS, negated, scalar=-offset), estimator)
        else:
            _kit_out(call, kit, negated, estimator)
    finally:
        kit.close()
        seq_rows_close(call, held)


def _score_mcd(slot: _Slot, call: _Call) raises:
    """`MinCovDet.score(X)` (the old door's MCD_OPN_SCORE: `mcd_score_run` over X, location_ and _precision, the
    same kit steps) into `call.value`."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _dense(call[].x, "X", estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: MinCovDet.score takes no sample_weight")
    var held = _rows(call, estimator)
    var p = slot[].features
    var kit = _kit(call)
    try:
        var x = _kit_x(kit, held)
        _mcd_retest(slot, call)
        var loc = _kit_operand(slot, call, kit, 0, 1, p)
        var precision = _kit_operand(slot, call, kit, 1, p, p)
        call[].value = mcd_score_run(kit, x, loc, precision)
    finally:
        kit.close()
        seq_rows_close(call, held)


#: lane w520-s3a: `error_norm(comp_cov, norm, scaling, squared)` named by its schema query (SCORE query 3), scikit-learn's
#: EmpiricalCovariance.error_norm, which MinCovDet and EllipticEnvelope inherit
comptime _MCD_QUERY_ERROR_NORM = 3


def _error_norm_mcd(slot: _Slot, call: _Call) raises:
    """`error_norm(comp_cov, norm='frobenius', scaling=True, squared=True)` of the fitted covariance_ (block 4) into
    `call.value`: ONE BODY with the covariance members' (covariance/words.mojo `cov_error_norm_run`, an x_prep
    program on the x_prep transport this kind's route carries in `second`), the same refusals in the same words
    (covariance/covariance_member.mojo `_score`). Once per call; X is comp_cov (p x p), nothing per row here."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    var p = slot[].features
    if (not call[].x.dense_host(MEMBER_F32) or call[].x.rows != p or call[].x.cols != p
            or call[].row_index.rows > 0):
        raise Error("ValueError: operands could not be broadcast together with shapes (" + String(call[].x.rows)
                    + "," + String(call[].x.cols) + ") (" + String(p) + "," + String(p) + ")")
    var norm = Int(_mcd_option(call, 0, Float64(COV_NORM_FROBENIUS)))
    if norm != COV_NORM_FROBENIUS and norm != COV_NORM_SPECTRAL:
        raise Error("NotImplementedError: Only spectral and frobenius norms are implemented")
    var flags = naive_bayes_route_image_flags[not MEMBER_ROUTE_COLUMN_HOST]()
    var dev_store = (flags & NB_ROUTE_DEV_STORE) != 0
    var plan = ClsRunPlan(call[].route.second, (flags & NB_ROUTE_OUT) != 0, (flags & NB_ROUTE_SCRATCH) != 0,
                          (flags & NB_ROUTE_RANGES) != 0, dev_store, dev_store and (flags & NB_ROUTE_TAKE_ROWS) != 0)
    call[].value = cov_error_norm_run(plan, call[].x.data, _address(slot, 4), p, norm,
                                      _mcd_option(call, 1, 1.0) != 0.0, _mcd_option(call, 2, 1.0) != 0.0)


from core.member_call_words import member_option as _mcd_option  # the method's keyword options, else its default


#: `correct_covariance(data)` and `reweight_covariance(data)` (lane w1107), TRANSFORM queries 4 and 5
comptime _MCD_QUERY_CORRECT = 4
comptime _MCD_QUERY_REWEIGHT = 5


def _step_mcd(slot: _Slot, call: _Call) raises:
    """scikit-learn's two steps of MinCovDet.fit as methods of the fitted state (lane w1107), over the kit bodies the fit
    runs (x_decomp/mcd_run.mojo). correct_covariance: the raw covariance corrected (p x p, into `dst`); dist_ divided by
    the same factor; the rows of `data` are read by nothing, as there. reweight_covariance: the rows whose dist_ is under
    the chi-squared bound give location_, covariance_, precision_, support_ and dist_ anew, and the three answers are
    exported by name (location_, XDECOMP_BLOCK_MCD_REWEIGHTED, the mask in `drawn`). offset_ is the fit's, as there.
    Nothing of the state changes when a step is refused. Once per call."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    var p = slot[].features
    var n = slot[].count
    if len(slot[].blocks) < _MCD_BLOCKS or len(slot[].blocks[3]) != p * p or len(slot[].blocks[5]) != n or (
            len(slot[].blocks[7]) != n):
        raise Error("ValueError: this " + estimator + " holds no raw estimate and no distances of its rows: fit it first")
    var reweights = call[].block == _MCD_QUERY_REWEIGHT
    _dense(call[].x, "X", estimator)
    var held = _rows(call, estimator)
    var kit = _kit(call)
    try:
        var dist = kit.borrow(_address(slot, 5), n, 1)
        if not reweights:
            var made = mcd_correct(kit, kit.borrow(_address(slot, 3), p, p), dist, kit.borrow(_address(slot, 7), n, 1))
            _kit_out(call, kit, made[0], estimator)
            var scaled = _kit_take(kit, made[1])
            swap(slot[].blocks[5], scaled)
            _ = len(scaled)  # the distances before, read by the kit through their address until here
            return
        var x = _kit_x(kit, held)
        if kit.nrows(x) != n or kit.ncols(x) != p:
            raise Error("ValueError: reweight_covariance takes the rows that the fit saw: (" + String(n) + ", " + String(p)
                        + "), got (" + String(kit.nrows(x)) + ", " + String(kit.ncols(x)) + ")")
        var fit = McdFit()
        var plain = mcd_reweight(kit, x, dist, slot[].words[3] != 0.0, fit)
        var location = _kit_take(kit, fit.loc)
        var precision = _kit_take(kit, fit.precision)
        var covariance = _kit_take(kit, fit.cov)
        var distances = _kit_take(kit, fit.dist)
        var support = _kit_take(kit, fit.support)
        var reweighted = _kit_take(kit, plain)
        var mask = List[UInt8](capacity=n)
        for i in range(n):  # small-loop(the answer's mask: a byte a row of a list that came down once)
            mask.append(UInt8(1) if support[i] != 0.0 else UInt8(0))
        _release(slot)  # the device copies of location_ and precision_ that queries kept
        swap(slot[].blocks[0], location)
        swap(slot[].blocks[1], precision)
        swap(slot[].blocks[4], covariance)
        swap(slot[].blocks[5], distances)
        swap(slot[].blocks[7], support)
        swap(slot[].mcd_reweighted, reweighted)
        swap(slot[].drawn, mask)
        slot[].drawn_rows = n
        _ = len(distances)  # as above
    finally:
        kit.close()
        seq_rows_close(call, held)


def _derived_mcd(slot: _Slot, call: _Call) raises:
    """TRANSFORM with MEMBER_DERIVED block 1: `get_precision()` (the old door's MCD_OPN_GET_PRECISION), the fitted
    _precision into `dst` (p x p), X not read, nothing uploaded (the old door read it with no query model: always
    admitted, never served from or kept on the device)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    if call[].block != 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a MinCovDet member derives block 1 (get_precision)")
    var p = slot[].features
    _dense(call[].dst, "the output buffer", estimator)
    if call[].dst.rows != p or call[].dst.cols != p:
        raise Error("ValueError: the output buffer holds n_features_in_ values per row")
    if (call[].flags & MEMBER_STATE_UNTESTED) != 0:
        # the old door's admission of _precision (`admit_x`, its scan and words), on every call
        if not host_all_finite_f32_strided(_address(slot, 1), p * 4, 4, p, p):
            raise Error("Input _precision contains NaN or infinity")
    if p > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=_F32P(unsafe_from_address=_address(slot, 1)),
                      count=p * p)


def _export_mcd(slot: _Slot, call: _Call) raises:
    var block = call[].block
    # block 8 (`_raw_dist`, a raw fit's distances) is saved last when the state holds it
    var have_raw = len(slot[].blocks) > _MCD_BLOCKS and len(slot[].blocks[_MCD_BLOCKS]) > 0
    var count = _MCD_BLOCKS + (1 if have_raw else 0)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an EllipticEnvelope member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else XDECOMP_BLOCK_COMPONENTS + block - 1
    var p = slot[].features
    var k = block - XDECOMP_BLOCK_COMPONENTS
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == XDECOMP_BLOCK_MCD_REWEIGHTED and len(slot[].mcd_reweighted) > 0:
        call[].dst = MemberMatrix(Int(slot[].mcd_reweighted.unsafe_ptr()), p, p)
    elif block == XDECOMP_BLOCK_RBM_DRAWN and slot[].drawn_rows >= 0:
        call[].dst = MemberMatrix(Int(slot[].drawn.unsafe_ptr()), 1, slot[].drawn_rows, MEMBER_U8)
    elif k == _MCD_BLOCKS and not have_raw:
        raise Error("AttributeError: '" + _name(slot) + "' object has no attribute '_raw_dist'")
    elif k >= 0 and k < len(slot[].blocks):
        var size = len(slot[].blocks[k])
        var rows = p if (k == 1 or k == 3 or k == 4) else 1
        call[].dst = MemberMatrix(_address(slot, k), rows, size // max(rows, 1))
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an EllipticEnvelope member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count + 1


def _import_mcd(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    var block = call[].block
    if slot[].fitted or len(slot[].blocks) != _MCD_BLOCKS + 1:
        slot[].clear()
        for _ in range(_MCD_BLOCKS + 1):  # driver-loop: the fitted blocks (lane w520-s3a: the ninth, raw distances)
            slot[].blocks.append(List[Float32]())
    var k = block - XDECOMP_BLOCK_COMPONENTS
    if block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 3:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the EllipticEnvelope scalars block is three host float64 words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=3, fill=0.0)
        for index in range(3):  # driver-loop: three fitted scalars
            slot[].scalars[index] = source[unsafe_offset=index]
    elif k >= 0 and k <= _MCD_BLOCKS:
        var size = call[].x.rows * call[].x.cols
        var words = List[Float32](length=size, fill=0.0)
        if size > 0:
            _dense(call[].x, "a fitted block", estimator)
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=size)
        slot[].blocks[k] = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an EllipticEnvelope member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != 3:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted EllipticEnvelope state needs its scalars block")
    var p = Int(slot[].scalars[0])
    if slot[].words[4] < 0.0:
        # a raw state holds the raw estimate's blocks alone (`_fit_mcd`), one of each a run of rows
        var runs = len(slot[].blocks[2]) // p if p > 0 else 0
        if runs < 1 or len(slot[].blocks[2]) != runs * p or len(slot[].blocks[3]) != runs * p * p:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted raw covariance state needs raw_location_ and raw_covariance_, of the fitted sizes")
    elif p < 1 or len(slot[].blocks[0]) != p or len(slot[].blocks[1]) != p * p:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted EllipticEnvelope state needs location_ and _precision, of the fitted sizes")
    slot[].count = Int(slot[].scalars[1])
    slot[].features = p
    slot[].fitted = True


def _mcd_width(asked: Int, mut dtype: Int) raises -> Int:
    # predict: one int32 label per row; decision_function and
    # score_samples: one float32 value per row.
    if asked == MEMBER_OP_PREDICT:
        dtype = MEMBER_I32
        return 1
    if asked == MEMBER_OP_DECISION or asked == MEMBER_OP_SCORE_SAMPLES:
        return 1
    member_unsupported("EllipticEnvelope", asked)
    return 0


# ---------------------------------------------------------------- LatentDirichletAllocation
# Kind 15: bindings/lda_native_door.mojo `lda_fit` / `lda_project` (one
# LDARequest through the route's table, core/decomp_factor_api.mojo
# `lda_call`). Blocks: 0 scalars [n_components_, n_features_in_, n_iter_,
# _draw, n_batch_iter_, bound_, doc_topic_prior_, topic_word_prior_]; 1
# components_ (n_components_ x n_features_in_); 2 exp_dirichlet_component_.
# The door passes the fitted host words per call (its kernel stages them),
# so the member does too; the spare output words of a query are the
# state's own block (a query never writes them: x_decomp/lda_owner.mojo
# 213-236), where the door allocates two fresh arrays per query.

comptime _LDA_FIT = 0
comptime _LDA_PARTIAL = 1
comptime _LDA_TRANSFORM = 2
comptime _LDA_SCORE = 3
comptime _LDA_PERPLEXITY = 4
#: `perplexity(X, sub_sampling=False)` as a schema SCORE query (lane P3-M-XDEC; core/schema/xdecomp.json): the
#: public door's XDECOMP_LDA_PERPLEXITY flag named by its query; sub_sampling is the method's option word 0.
comptime _LDA_QUERY_PERPLEXITY = 1


def _lda_request_words(w: MutPointer[Float64, MutUntrackedOrigin], op: Int, comps_in: Int, exp_in: Int,
                       comps_out: Int, exp_out: Int, dst: Int, nc: Int, fresh: Bool, flag: Bool, online: Bool,
                       batch: Int, total: Float64, refusal: Int, draw: Int, n_batch_iter: Int, doc: Float64,
                       topic: Float64, held: SeqRows, history: Int = 0) -> LDARequest:
    """The LDARequest of `op` with the iteration and tolerance words read from `w` (the state's NEW words, or THE
    CALL'S WORDS: the same positions [6] .. [14]). `history`: a fit's FitHistory address (lane w530-t11b), else 0."""
    return LDARequest(op, _host_x(held), comps_in, exp_in, comps_out, exp_out, dst, held.n, held.d,
                      nc, fresh, flag, Int(w[unsafe_offset=6]), online, batch, Int(w[unsafe_offset=7]),
                      Int(w[unsafe_offset=8]), Int(w[unsafe_offset=9]), refusal, draw, n_batch_iter, doc, topic, w[unsafe_offset=10], w[unsafe_offset=11], w[unsafe_offset=12], total,
                      w[unsafe_offset=14], _pool_of(held), history)


def _lda_request(slot: _Slot, call: _Call, op: Int, comps_in: Int, exp_in: Int, comps_out: Int, exp_out: Int,
                 dst: Int, nc: Int, fresh: Bool, total: Float64, refusal: Int, draw: Int, n_batch_iter: Int,
                 doc: Float64, topic: Float64, held: SeqRows, history: Int = 0) -> LDARequest:
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var online = op == _LDA_FIT and w[unsafe_offset=4] != 0.0
    return _lda_request_words(w, op, comps_in, exp_in, comps_out, exp_out, dst, nc, fresh, op == _LDA_TRANSFORM,
                              online, Int(w[unsafe_offset=5]) if online else 1, total, refusal, draw, n_batch_iter, doc, topic, held,
                              history)


def _fit_lda(slot: _Slot, call: _Call) raises:
    """THE RESIDENT ROUTE wrapper (lane vdf-scope-neural3): `_fit_lda_rows` over the call's rows (`_rows`)."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    var held = _rows(call, estimator)
    try:
        _fit_lda_rows(slot, call, held)
    finally:
        seq_rows_close(call, held)


def _fit_lda_rows(slot: _Slot, call: _Call, held: SeqRows) raises:
    """`lda_fit` over the caller's X (fresh state: draw 0, n_batch_iter 1,
    total_samples = rows); fit_output TRANSFORM = fit_transform's normalized
    transform of the same X."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    slot[].clear()
    var nc = Int(slot[].words[1])
    var v = call[].x.cols
    slot[].blocks.append(List[Float32](length=max(nc * v, 1), fill=Float32(0)))
    slot[].blocks.append(List[Float32](length=max(nc * v, 1), fill=Float32(0)))
    var spare = _address(slot, 0)
    # store_history (lane w530-t11b): NEW word 15, read once per fit; one row [perplexity, iteration] at each
    # evaluation (every evaluate_every passes: max_iter / evaluate_every rows at most)
    var every = Int(slot[].words[9])
    var history = _history_begin(slot, slot[].words[15] != 0.0, 2,
                                 (max(Int(slot[].words[6]), 0) // every + 1) if every > 0 else 1)
    var request = _lda_request(slot, call, _LDA_FIT, spare, spare, _address(slot, 0), _address(slot, 1), spare, nc,
                               True, Float64(held.n), LDA_REFUSAL_FIT, 0, 1, slot[].words[2],
                               slot[].words[3], held, history)
    var answer = lda_call(call[].route.entry, request)
    # evaluate_every <= 0 (the default) evaluates no perplexity inside the loop: the history keeps no rows; the
    # final bound and the iterations are bound_ and n_iter_ already, never recorded a second time under history_
    var scalars = _four(nc, v, answer.iterations, answer.draw)
    scalars.append(Float64(answer.n_batch_iter))
    scalars.append(answer.value)
    scalars.append(slot[].words[2])
    scalars.append(slot[].words[3])
    slot[].scalars = scalars^
    slot[].count = nc
    slot[].features = v
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _query_lda_rows(slot, call, _LDA_TRANSFORM, held)


def _query_lda(slot: _Slot, call: _Call, op: Int) raises:
    """THE RESIDENT ROUTE wrapper (lane vdf-scope-neural3): `_query_lda_rows` over the call's rows (`_rows`)."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    var held = _rows(call, estimator)
    try:
        _query_lda_rows(slot, call, op, held)
    finally:
        seq_rows_close(call, held)


def _query_lda_rows(slot: _Slot, call: _Call, op: Int, held: SeqRows) raises:
    """`lda_project`: transform (normalize=True, rows x n_components_)
    or score (the approximate bound into `call.value`)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _dense(call[].x, "X", estimator)
    var nc = slot[].count
    var dst = _address(slot, 0)
    if op == _LDA_TRANSFORM:
        _dense(call[].dst, "the output buffer", estimator)
        if call[].dst.rows != held.n or call[].dst.cols != nc:
            raise Error("ValueError: the output buffer holds " + String(nc) + " values per row of X")
        dst = call[].dst.data
    elif call[].weights.rows > 0:
        raise Error("TypeError: LatentDirichletAllocation.score takes no sample_weight")
    if (call[].flags & MEMBER_STATE_UNTESTED) != 0:
        _lda_retest(slot)
    var spare = _address(slot, 0)
    var request: LDARequest
    if call[].param_count == XDECOMP_LDA_CALL_WORDS and call[].params:
        # THE CALL'S WORDS (the public door): the estimator's words of this call, as the old door's `_run` read
        # them per call; the never-written slots as the door passed them (the components, exp_dirichlet).
        var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        request = _lda_request_words(w, op, _address(slot, 0), _address(slot, 1), spare, _address(slot, 1), dst, nc,
                                     False, w[unsafe_offset=17] != 0.0, False, 1, w[unsafe_offset=13], LDA_REFUSAL_TRANSFORM, Int(w[unsafe_offset=15]),
                                     Int(w[unsafe_offset=16]), w[unsafe_offset=2], w[unsafe_offset=3], held)
    elif call[].param_count == 1 and call[].params:
        # THE METHOD'S KEYWORD (lane P3-M-XDEC; the C library and the Mojo API): option word 0 is transform's and
        # fit_transform's `normalize`, or perplexity's `sub_sampling`, the flag the door's call words carry at [17];
        # every other word is the state's own, as below
        var flag = _F64P(unsafe_from_address=call[].params)[unsafe_offset=0] != 0.0
        var own = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
        request = _lda_request_words(own, op, _address(slot, 0), _address(slot, 1), spare, spare, dst, nc, False,
                                     flag, False, 1, slot[].words[13], LDA_REFUSAL_TRANSFORM, Int(slot[].scalars[3]),
                                     Int(slot[].scalars[4]), slot[].scalars[6], slot[].scalars[7], held)
    else:
        request = _lda_request(slot, call, op, _address(slot, 0), _address(slot, 1), spare, spare, dst, nc, False,
                               slot[].words[13], LDA_REFUSAL_TRANSFORM, Int(slot[].scalars[3]),
                               Int(slot[].scalars[4]), slot[].scalars[6], slot[].scalars[7], held)
    var answer = lda_call(call[].route.entry, request)
    if op == _LDA_SCORE or op == _LDA_PERPLEXITY:
        call[].value = answer.value


def _lda_retest(slot: _Slot) raises:
    """MEMBER_STATE_UNTESTED (the public door: the two blocks are the public components_ and
    exp_dirichlet_component_, writable views): the old door's per-call admission scan of both
    (`admit_x(..., 2, name)`: the same parallel `host_all_finite_f32_strided`, in its order and words), so a value
    written in place is still refused."""
    var v = slot[].features
    if not host_all_finite_f32_strided(_address(slot, 0), v * 4, 4, slot[].count, v):
        raise Error("Input components_ contains NaN or infinity")
    if not host_all_finite_f32_strided(_address(slot, 1), v * 4, 4, slot[].count, v):
        raise Error("Input exp_dirichlet_component_ contains NaN or infinity")


def _partial_lda(slot: _Slot, call: _Call) raises:
    """`LatentDirichletAllocation.partial_fit` (bindings/lda_native_door.mojo `lda_partial_fit` / `_run`,
    recoverable at the parent of the switch commit): one online pass, the door's LDARequest (op 1, its refusal
    word) over this call's X with the PREVIOUS state's components and exp_dirichlet_component_ (none for the first
    batch) into this state's two new blocks, as the door wrote two new arrays per call. The previous state is read
    only; n_iter_ and bound_ are carried from it (a partial_fit does not write them)."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    # THE WORDS OF THIS BATCH: the door's nineteen call words, or (param_count 0) the state's own
    # (`_lda_own_partial`): read once here into locals, nothing built per call
    var own = _lda_own_partial(slot, call)
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=own.words_at)
    var fresh = own.fresh
    var previous_state = own.previous_state
    var held = _rows(call, estimator)
    try:
        var v = call[].x.cols
        var nc = Int(w[unsafe_offset=1])
        var iterations = Float64(0.0)
        var bound = Float64(0.0)
        var prior_c = 0
        var prior_e = 0
        if not fresh:
            if previous_state == 0:
                raise Error("mojolearn: internal error (please report it): a LatentDirichletAllocation partial_fit after the first batch reads the "
                    + "previous state")
            var prior = _Slot(unsafe_from_address=_STORE.lookup(previous_state))
            if not prior[].fitted or prior[].kind() != XDECOMP_KIND_LDA:
                raise Error("NotFittedError: the previous LatentDirichletAllocation state is not fitted")
            if (call[].flags & MEMBER_STATE_UNTESTED) != 0:
                _lda_retest(prior)
            # the door's nc: the fitted components_' rows
            nc = prior[].count
            prior_c = _address(prior, 0)
            prior_e = _address(prior, 1)
            iterations = prior[].scalars[2]
            bound = prior[].scalars[5]
        # The door's two new (nc x v) arrays: this state's blocks.
        var blocks = List[List[Float32]]()
        blocks.append(List[Float32](length=max(nc * v, 1), fill=Float32(0)))
        blocks.append(List[Float32](length=max(nc * v, 1), fill=Float32(0)))
        var comps = Int(blocks[0].unsafe_ptr())
        var exp_dir = Int(blocks[1].unsafe_ptr())
        var request = _lda_request_words(w, _LDA_PARTIAL, comps if fresh else prior_c, comps if fresh else prior_e,
                                         comps, exp_dir, comps, nc, fresh, False, False, own.batch, w[unsafe_offset=13],
                                         LDA_REFUSAL_PARTIAL_FIT, own.draw, own.n_batch_iter, own.doc, own.topic,
                                         held)
        var answer = lda_call(call[].route.entry, request)
        slot[].clear()
        slot[].blocks = blocks^
        var scalars: List[Float64] = [Float64(nc), Float64(v), iterations, Float64(answer.draw),
                                      Float64(answer.n_batch_iter), bound, own.doc, own.topic]
        slot[].scalars = scalars^
        slot[].count = nc
        slot[].features = v
        slot[].fitted = True
    finally:
        seq_rows_close(call, held)


@fieldwise_init
struct _LdaPartialWords(Copyable, Movable):
    """The words of one LatentDirichletAllocation partial_fit batch (`_lda_own_partial`): `words_at` the words
    [1] n_components, [6] .. [14] the iteration and tolerance words (`_lda_request_words` reads them, [13]
    total_samples), and the door's per-call words as values."""
    var words_at: Int
    var fresh: Bool
    var previous_state: Int
    var batch: Int
    var draw: Int
    var n_batch_iter: Int
    var doc: Float64
    var topic: Float64


def _lda_own_partial(slot: _Slot, call: _Call) raises -> _LdaPartialWords:
    """THE WORDS OF ONE PARTIAL_FIT BATCH. The public door's nineteen call words (`lda_public_partial_fit`: the
    estimator's words read per call, as the old door's `_run`), or, with no call words (param_count 0: the C
    library and the Mojo API, whose state is the estimator, as IncrementalPCA's `_partial_ipca`; lane P3-M-XDEC),
    THE STATE'S OWN: the NEW words in place (n_components [1], max_iter .. perp_tol [6] .. [14], total_samples [13],
    the seed word [8]), batch_size NEW word [5] (read on every partial_fit whatever learning_method, as the door's
    `_batch_size`: refused below in its words; core/xdecomp_schema.mojo `lda_batch_size_hook` packs 0 for a value
    the door would refuse), the fitted priors and counters `_draw` / `n_batch_iter_` from the fitted scalars (an
    unfitted state: the NEW priors, 1 / n_components for None, and 0 / 1, the door's `_init_fields`), the previous
    state THIS one (read by the request before its blocks are replaced: the new rooms are swapped in after the
    call). Lane AUDIT-P3-M-XDEC: the state's own words are read in place (was a 19-word list built and copied per
    batch). Once per partial_fit; nothing per row."""
    if call[].param_count != 0:
        if call[].param_count != XDECOMP_LDA_PARTIAL_WORDS or not call[].params:
            raise Error("mojolearn: internal error (please report it): a LatentDirichletAllocation partial_fit takes nineteen words (the call's words, "
                + "n_components, batch_size, the first-batch word and the previous state)")
        var w = _F64P(unsafe_from_address=call[].params)
        return _LdaPartialWords(call[].params, w[unsafe_offset=17] != 0.0, Int(w[unsafe_offset=18]), Int(w[unsafe_offset=5]), Int(w[unsafe_offset=15]), Int(w[unsafe_offset=16]), w[unsafe_offset=2],
                                w[unsafe_offset=3])
    var words_at = Int(slot[].words.unsafe_ptr())
    var batch = slot[].words[5]
    if batch < 1.0:
        # the door's `_batch_size` (bindings/lda_native_door.mojo:130-137), after X's admission as there
        raise Error("batch_size must be a positive integer")
    if not slot[].fitted:
        return _LdaPartialWords(words_at, True, call[].state, Int(batch), 0, 1, slot[].words[2], slot[].words[3])
    if len(slot[].scalars) < 8:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted LatentDirichletAllocation state needs its scalars block")
    return _LdaPartialWords(words_at, False, call[].state, Int(batch), Int(slot[].scalars[3]),
                            Int(slot[].scalars[4]), slot[].scalars[6], slot[].scalars[7])


def _export_lda(slot: _Slot, call: _Call) raises:
    var block = call[].block
    var held = 3 + history_walk_count(slot[].history)  # a kept history is the walk's last block (lane w530-t11b)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= held:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LatentDirichletAllocation member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else (
            MEMBER_BLOCK_HISTORY if block == 3 else XDECOMP_BLOCK_COMPONENTS + block - 1)
    if block == MEMBER_BLOCK_HISTORY:
        _export_history(slot, call, held)
        return
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == XDECOMP_BLOCK_COMPONENTS or block == XDECOMP_BLOCK_COMPONENTS + 1:
        call[].dst = MemberMatrix(_address(slot, block - XDECOMP_BLOCK_COMPONENTS), slot[].count, slot[].features)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LatentDirichletAllocation member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = held


def _import_lda(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    var block = call[].block
    if slot[].fitted or len(slot[].blocks) != 2:
        slot[].clear()
        for _ in range(2):  # driver-loop: two fitted blocks
            slot[].blocks.append(List[Float32]())
    if block == MEMBER_BLOCK_HISTORY:
        history_import(slot[].history, call)  # a saved history, the walk's last block (lane w530-t11b)
    elif block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 8:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the LatentDirichletAllocation scalars block is eight host float64 words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=8, fill=0.0)
        for index in range(8):  # driver-loop: eight fitted scalars
            slot[].scalars[index] = source[unsafe_offset=index]
    elif block == XDECOMP_BLOCK_COMPONENTS or block == XDECOMP_BLOCK_COMPONENTS + 1:
        var size = call[].x.rows * call[].x.cols
        var words = List[Float32](length=size, fill=0.0)
        if size > 0:
            _dense(call[].x, "a fitted block", estimator)
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=size)
        slot[].blocks[block - XDECOMP_BLOCK_COMPONENTS] = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LatentDirichletAllocation member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != 8:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted LatentDirichletAllocation state needs its scalars block")
    var nc = Int(slot[].scalars[0])
    var v = Int(slot[].scalars[1])
    if nc < 1 or v < 1 or len(slot[].blocks[0]) != nc * v or len(slot[].blocks[1]) != nc * v:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted LatentDirichletAllocation state needs every fitted block, of the fitted sizes")
    slot[].count = nc
    slot[].features = v
    slot[].fitted = True


# ---------------------------------------------------------------- random projections


def _fit_rp(slot: _Slot, call: _Call) raises:
    """bindings/rp_native_door.mojo `rp_fit`: the target dimension, the
    density, one RPFitRequest through the route's operations table."""
    var estimator = _name(slot)
    _dense(call[].x, "X", estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    var held = _rows(call, estimator)
    try:
        _fit_rp_rows(slot, call, held)
    finally:
        seq_rows_close(call, held)


def _fit_rp_rows(slot: _Slot, call: _Call, rows: SeqRows) raises:
    """`_fit_rp` over the call's rows. The fit reads X's shape only, except a FUSED build's scan of the host words
    for a non-finite value: a resident X (a pool id) is one the caller already scanned (no MEMBER_CAN_TEST_ROWS),
    so it takes the unfused draw (`fused_ok` False), whose components are the fused draw's bits (the host column
    has no fused form and matches both)."""
    var n = rows.n
    var d = rows.d
    var sparse = slot[].kind() == XDECOMP_KIND_SRP
    var auto = slot[].words[1] < 0.0
    var kc = 0
    if auto:
        var eps = slot[].words[2]
        var bound = jl_bound(eps, Float64(n))
        # The door compares the published (truncated) integer.
        var too_large = not (bound < 9.0e18)
        var whole = 0 if too_large else Int(bound)
        # Python's str of a float (core/member_schema_text.mojo `schema_float_repr`, afam1-e2 A1): the C path's
        # text is the Python door's (bindings/member_xdecomp_boundary_door.mojo `_rp_fit_words` :2337-2345)
        var shown = schema_float_repr(bound) if too_large else String(whole)
        if not too_large and whole <= 0:
            raise Error("eps=" + schema_float_repr(eps) + " and n_samples=" + String(n)
                        + " lead to a target dimension of " + shown + " which is invalid")
        if too_large or d < whole:
            raise Error("eps=" + schema_float_repr(eps) + " and n_samples=" + String(n) + " lead to a target dimension of "
                        + shown + " which is larger than the original space with n_features=" + String(d))
        kc = whole
    else:
        kc = Int(slot[].words[1])
    var density = Float64(0.0)
    if sparse:
        # RUN (core/rp_native_run.mojo): the door's density decision and range (lane typed-core-L5).
        density = rp_density(d, slot[].words[3] < 0.0, slot[].words[3])
        if not rp_density_ok(density):
            raise Error("Expected density in range ]0, 1], got: " + schema_float_repr(density))
    var inverse = slot[].words[4] != 0.0
    _release(slot)
    slot[].clear()
    slot[].blocks.append(List[Float32](length=max(kc * d, 1), fill=Float32(0)))
    slot[].blocks.append(List[Float32](length=(d * kc) if inverse else 0, fill=Float32(0)))
    var components = _address(slot, 0)
    var host_x = rows.x >= 0
    # A resident X: the components' own address fills the never-null word; the unfused fit reads no X value.
    var request = RPFitRequest(rows.x if host_x else components, components, _address(slot, 1) if inverse else components,
        n, d, kc, sparse, Int(slot[].words[5]), inverse,
        host_x and rp_fit_fused_ok(auto, inverse, (call[].flags & MEMBER_X_FROM_SPARSE) != 0), density)
    var bad = rp_fit_call(call[].route.entry, request)
    if bad >= 0:
        slot[].clear()
        raise Error("X: input must be finite; NaN/inf are unsupported")
    slot[].count = kc
    slot[].features = d
    slot[].scalars = [Float64(kc), Float64(d), density, 1.0 if inverse else 0.0]
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _query_rp_rows(slot, call, False, rows)


def _rp_pool(slot: _Slot, call: _Call, k: Int, words: Int) raises -> Int:
    """The pool id of fitted block `k` on the route's device: kept, else
    uploaded once (the door's `decomp_resident_operand`), else -1 (a host
    binding: the projection reads the host words)."""
    if slot[].handles[k] >= 0 or (call[].route.flags & XDECOMP_ROUTE_POOL) == 0 or words < 1:
        return slot[].handles[k]
    var entry = call[].route.entry
    var sizes: List[Int] = [words]
    var handle = entry_ref_call(entry, XD_DEV_ALLOC, List[Int](), sizes, List[Float64]())
    try:
        var source: List[Int] = [_kit_block_at(slot, k)]  # once per state and block (SparseCoder's may be lent)
        var upload: List[Int] = [handle, words]
        _ = entry_ref_call(entry, XD_DEV_UPLOAD, source, upload, List[Float64]())
    except error:
        var ids: List[Int] = [handle]
        _ = entry_ref_call(entry, XD_DEV_FREE, List[Int](), ids, List[Float64]())
        raise error^
    # One state is driven through one route (its plan's): the entry that
    # uploads is the entry that frees. A concurrent first upload kept first: ours goes now (no kernel read it).
    var kept = _publish_handle(slot, k, handle, entry)
    if kept != handle:
        var ids: List[Int] = [handle]
        _ = entry_ref_call(entry, XD_DEV_FREE, List[Int](), ids, List[Float64]())
    return kept


def _rp_lazy_inverse(slot: _Slot, call: _Call, kc: Int, d: Int) raises:
    """THE KEPT PSEUDO-INVERSE of a state fitted (or imported) without inverse_components_ (orchestrator's decision,
    2026-12-06): made at the state's first inverse_transform into block 1 (the room a compute_inverse_components=True
    fit fills; empty until then) by the entry's XD_RP_PROJECT word 3 (x_decomp/rp_owner.mojo `rp_project_run`
    `pinv`: the fit's `kit_pinv_rows`, same routine and order, from the components' words or their pool copy), and
    kept until the state's refit, import or free (each rebuilds `blocks`; components_ changes in no other way: the
    Python door freezes the public components_ array at that first call, bindings/member_xdecomp_boundary_door.mojo
    `rp_public_query`, and an assigned one is a hold miss, a new state). Scalars word 3 stays 0, so a save and the
    fitted digest carry no inverse block (`_export_rp`). TWO THREADS on one state: the fill is published under the
    store's lock, first one kept (the other's words are dropped: the same bits), and a call reads block 1 only after
    this returns, when it is filled and never replaced until a refit. Per inverse call on such a state: one lock and
    one compare; the routine runs once per fitted state."""
    var lock = _STORE.lock_word()
    var filled = False
    shared_slot_lock(lock)
    try:
        filled = len(slot[].blocks[1]) == d * kc
    finally:
        shared_slot_unlock(lock)
    if filled:
        return
    var words = List[Float32](length=d * kc, fill=Float32(0.0))
    var pool = _rp_pool(slot, call, 0, kc * d)
    # X is not read (word 3 = RP_PROJECT_PINV): the components' address fills the never-null X word, 0 rows
    var request = RPProjectRequest(_address(slot, 0), _address(slot, 0), Int(words.unsafe_ptr()), 0, kc, d,
        RP_PROJECT_PINV, pool, -1)
    _ = rp_project_call(call[].route.entry, request)
    shared_slot_lock(lock)
    try:
        if len(slot[].blocks[1]) != d * kc:
            swap(slot[].blocks[1], words)   # the state keeps these words; `words` leaves holding the empty room
    finally:
        shared_slot_unlock(lock)
    _ = len(words)


def _query_rp(slot: _Slot, call: _Call, inverse: Bool) raises:
    """`rp_project`: transform (X components_^T, the tiled projection of an
    admitted X) or inverse_transform (X inverse_components_^T)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _dense(call[].x, "X", estimator)
    var held = _rows(call, estimator)
    try:
        _query_rp_rows(slot, call, inverse, held)
    finally:
        seq_rows_close(call, held)


def _query_rp_rows(slot: _Slot, call: _Call, inverse: Bool, held: SeqRows) raises:
    """`_query_rp` over the call's rows: a resident X goes to XD_RP_PROJECT as its pool id (word 5)."""
    var estimator = _name(slot)
    _dense(call[].dst, "the output buffer", estimator)
    var rows = held.n
    var kc = slot[].count
    var d = slot[].features
    # inverse_transform of a state without inverse_components_ (compute_inverse_components=False; Andrew 2026-12-06:
    # do what scikit-learn does, which computes `_compute_inverse_components()` on the fly): the pseudo-inverse of
    # components_ is made at the FIRST such call and kept with the fitted state (`_rp_lazy_inverse`; orchestrator's
    # decision 2026-12-06, AGENTS.md Care: hoist what does not change across calls), so later calls pay one lock and
    # one compare. Every inverse_transform then takes the stored inverse's product, so its bits are the bits of a
    # compute_inverse_components=True fit's inverse_transform (same pseudo-inverse routine and order, same product).
    # Before 2026-12-06 this was refused ("inverse_transform needs compute_inverse_components=True").
    var pinv = inverse and slot[].scalars[3] == 0.0
    if inverse:
        decomp_gemm_check(call[].x.cols, kc)
    else:
        rp_check_features(call[].x.cols, d, estimator)  # RUN: the door's refusal
    var width = d if inverse else kc
    if call[].dst.rows != rows or call[].dst.cols != width:
        raise Error("ValueError: the output buffer holds " + String(width) + " values per row of X")
    if pinv:
        _rp_lazy_inverse(slot, call, kc, d)
    var k = 1 if inverse else 0
    var pool = _rp_pool(slot, call, k, kc * d)
    # The door's route (bindings/rp_native_door.mojo `rp_project`, lane typed-core-L5 wave 4): a densified
    # sparse X (MEMBER_X_FROM_SPARSE) takes the plain product; a host X its caller did not test
    # (MEMBER_X_UNTESTED, a transform only: the door's `unchecked`) goes to the tiled projection as tiled 2,
    # whose device flag (or the driver's one host scan where the tile does not run) is the finite test.
    var sparse_input = (call[].flags & MEMBER_X_FROM_SPARSE) != 0
    var untested = (call[].flags & MEMBER_X_UNTESTED) != 0 and not inverse and held.x >= 0
    var request = RPProjectRequest(held.x if held.x >= 0 else 0, _address(slot, k), call[].dst.data, rows,
        call[].x.cols, width, rp_project_tiled(inverse, sparse_input, untested), pool, _pool_of(held))
    if rp_project_call(call[].route.entry, request) != 0:
        if untested:
            # the entry wording of a deferred test (core/member_abi.mojo MEMBER_X_UNTESTED): the caller's
            # UNPACK maps it to the admission's words (admitted_finite_entry_refuse), as the door did
            raise Error("mojolearn: X contains NaN or infinity")
        raise Error("X: input must be finite; NaN/inf are unsupported")


def _export_rp(slot: _Slot, call: _Call) raises:
    var block = call[].block
    # THE BLOCKS THIS STATE HOLDS (lane cfix-e): scalars, components_, and inverse_components_ only when the scalars
    # say it was computed. The count was 3 for every state, so a save or the fitted digest of a state fitted with
    # compute_inverse_components=False asked for block 65 and was refused (capi_smoke 2026-12-05).
    var held = 3 if slot[].scalars[3] != 0.0 else 2
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= held:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a random projection member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else XDECOMP_BLOCK_COMPONENTS + block - 1
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == XDECOMP_BLOCK_COMPONENTS:
        call[].dst = MemberMatrix(_address(slot, 0), slot[].count, slot[].features)
    elif block == XDECOMP_BLOCK_RP_INVERSE and slot[].scalars[3] != 0.0:
        call[].dst = MemberMatrix(_address(slot, 1), slot[].features, slot[].count)
    elif block == XDECOMP_BLOCK_RP_INVERSE:
        # inverse_components_ read by name from a state fitted with compute_inverse_components=False (lane
        # P3-M-XDEC): scikit-learn's object has no such attribute (the kept pseudo-inverse of a first
        # inverse_transform is not it: `_rp_lazy_inverse`), so the read is refused in Python's words
        raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'inverse_components_'")
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a random projection member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = held


def _assigned(slot: _Slot, call: _Call) raises -> Bool:
    """THE ASSIGNMENT of a fitted attribute (core/member_schema_run.mojo `schema_attribute_assign`, MEMBER_IMPORT_SET:
    `components_ = a`, ALS `item_factors = a`): one family block of a FITTED state replaced at its fitted size, the
    state kept fitted. True when it was one (the caller returns); False for every other import (a load walk into a fresh
    state). ONE body for every kind whose fitted blocks are `slot.blocks[block - XDECOMP_BLOCK_COMPONENTS]` (lane w14-core
    item 2: was the random projections' own copy, lane core10; IncrementalPCA and ALS cleared the state, so the
    assignment unfitted them). Once per assignment; two compares for every other import."""
    if (call[].flags & MEMBER_IMPORT_SET) == 0 or not slot[].fitted:
        return False
    var estimator = _name(slot)
    var at = call[].block - XDECOMP_BLOCK_COMPONENTS
    if at < 0 or at >= len(slot[].blocks) or len(slot[].blocks[at]) == 0:
        raise Error("AttributeError: " + estimator + ": this fitted block (" + String(call[].block) + ") is not "
            + "assignable")
    var size = call[].x.rows * call[].x.cols
    # lane w17-core (w17-python C4: IncrementalPCA `components_ = components_` refused "the assigned block has 18
    # values, the fitted one 36"): the fitted size is the block's PRESENTED one (`_export`), not its room: an
    # IncrementalPCA keeps rooms for its partial fits (components cols x cols, every vector cols) and presents count x
    # features / 1 x features / 1 x count. The values go into the room's first words, so the room stays for the next
    # partial_fit; every other kind's block is exactly its presented size, as before
    var fitted = len(slot[].blocks[at])
    if slot[].kind() == XDECOMP_KIND_IPCA:
        var block = call[].block
        fitted = slot[].count * slot[].features if block == XDECOMP_BLOCK_COMPONENTS else (
            slot[].features if (block == XDECOMP_BLOCK_MEAN or block == XDECOMP_BLOCK_VAR) else slot[].count)
    if size != fitted or size > len(slot[].blocks[at]):
        raise Error("ValueError: " + estimator + ": the assigned block has " + String(size) + " values, the fitted "
            + "one " + String(fitted))
    _dense(call[].x, "a fitted block", estimator)
    if call[].x.data != Int(slot[].blocks[at].unsafe_ptr()):  # (its own view given back: nothing to copy)
        unsafe_memcpy(dest=slot[].blocks[at].unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=size)
    return True


def _import_rp(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    var block = call[].block
    if slot[].fitted or len(slot[].blocks) != 2:
        slot[].clear()
        slot[].blocks.append(List[Float32]())
        slot[].blocks.append(List[Float32]())
    if block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != _RP_SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is four host float64 words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=_RP_SCALARS, fill=0.0)
        for index in range(_RP_SCALARS):  # driver-loop: four fitted scalars
            slot[].scalars[index] = source[unsafe_offset=index]
    elif block == XDECOMP_BLOCK_COMPONENTS or block == XDECOMP_BLOCK_RP_INVERSE:
        var size = call[].x.rows * call[].x.cols
        var words = List[Float32](length=size, fill=0.0)
        if size > 0:
            _dense(call[].x, "a fitted block", estimator)
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=size)
        slot[].blocks[block - XDECOMP_BLOCK_COMPONENTS] = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _RP_SCALARS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its scalars block")
    var kc = Int(slot[].scalars[0])
    var d = Int(slot[].scalars[1])
    var inverse_size = len(slot[].blocks[1])
    if (kc < 1 or d < 1 or len(slot[].blocks[0]) != kc * d
            or (slot[].scalars[3] != 0.0 and inverse_size != d * kc)
            or (slot[].scalars[3] == 0.0 and inverse_size != 0)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs every fitted block, of the fitted sizes")
    slot[].count = kc
    slot[].features = d
    slot[].fitted = True


# ---------------------------------------------------------------- Isomap (16), LocallyLinearEmbedding (17)
# The other kit: core/mani_kit_run.mojo `MRun`, with ONE image built from
# the route (the door's `mk_image`, read at admit): entry = call.route.entry
# (the x_decomp table of the estimator's binding), params [1] the image's
# capability word, [2] the ordered-LLE word, [3] the binding key its pool ids
# are keyed by (so a pool id here is one the door's owners would accept).
# The fitted matrices are the door's `_ManifoldMatrix` owners (mk_owner /
# mk_fitted / mk_keep): each held as host words (`blocks[i]`) and / or an
# x_decomp pool id on the route's image (`handles[i]`), the side the fit left
# it on, plus the copy a query made for the other side (kept, as mk_keep
# keeps it); handles[_MANI_ONE] = the image's 1-word device zero (the door
# caches it per binding in its context). Freed at refit, import and free.
# LIFETIME: the state OWNS every matrix. Training X is the kit's admission
# copy (`from_snapshot`: a host copy or a device upload, the one copy the
# door's fit makes too) exported into the state; nothing points into a fit
# buffer after FIT returns: MEMBER_BORROWS_FIT is clear for both kinds (as
# for every XDecomp kind: each copies what it keeps, SparseCoder included).
# MEMBER_CAN_TEST_ROWS is NOT set: from_snapshot refuses non-finite X in
# every fit / transform, but whether those are the estimator's first words
# (the door's own admission runs before it) was not read; the caller scans.

comptime _ISO_MATS = 9  # mk_owner order of the door's fit: d, col, allm, w, v, em, kc, iv, fit_x
comptime _ISO_D = 0
comptime _ISO_COL = 1
comptime _ISO_ALL = 2
comptime _ISO_W = 3
comptime _ISO_V = 4
comptime _ISO_EM = 5
comptime _ISO_KC = 6
comptime _ISO_IV = 7
comptime _ISO_FITX = 8
comptime _LLE_MATS = 2  # em, fit_x
comptime _LLE_EM = 0
comptime _LLE_FITX = 1
comptime _MDS_MATS = 2  # lane mf-member8: dissimilarity_matrix_, embedding_
comptime _MDS_DIS = 0
comptime _MDS_EM = 1
comptime _CMDS_MATS = 3  # wave 5: dissimilarity_matrix_, eigenvalues_, embedding_
comptime _CMDS_DIS = 0
comptime _CMDS_VALUES = 1
comptime _CMDS_EM = 2
comptime _MANI_HEAD = 4  # [n, features, n_components, components (Isomap) / reconstruction_error (LLE)]
comptime _MANI_ONE = 9
comptime _MANI_HANDLES = 10


def _is_mani(kind: Int) -> Bool:
    return (kind == XDECOMP_KIND_ISOMAP or kind == XDECOMP_KIND_LLE or kind == XDECOMP_KIND_MDS
            or kind == XDECOMP_KIND_CMDS)


@always_inline
def _mani_components_word8(kind: Int) -> Bool:
    """n_components is NEW word [8] of Isomap and MDS, word [6] of LocallyLinearEmbedding and ClassicalMDS."""
    return kind == XDECOMP_KIND_ISOMAP or kind == XDECOMP_KIND_MDS


def _mani_count(slot: _Slot) -> Int:
    if slot[].kind() == XDECOMP_KIND_ISOMAP:
        return _ISO_MATS
    if slot[].kind() == XDECOMP_KIND_MDS:
        return _MDS_MATS
    if slot[].kind() == XDECOMP_KIND_CMDS:
        return _CMDS_MATS
    return _LLE_MATS


def _mani_scalars(slot: _Slot) -> Int:
    """The scalars block's word count: the head, (rows, cols) per matrix, and
    MDS's n_iter_ last (lane mf-member8)."""
    var count = _MANI_HEAD + 2 * _mani_count(slot)
    return count + 1 if slot[].kind() == XDECOMP_KIND_MDS else count


def _mani_ready(slot: _Slot):
    """Handles sized for the kind's matrices and the device zero (a release
    resets them to the family's five, all -1)."""
    if len(slot[].handles) >= _MANI_HANDLES:
        return
    var grown = List[Int](length=_MANI_HANDLES, fill=-1)
    for i in range(len(slot[].handles)):  # driver-loop: at most five handles
        grown[i] = slot[].handles[i]
    slot[].handles = grown^


def _mani_image(slot: _Slot, call: _Call) -> MImage:
    """bindings/mani_kit_door.mojo `mk_image` from the admitted words."""
    return MImage(call[].route.entry, Int(slot[].words[3]), Int(slot[].words[1]), slot[].words[2] != 0.0,
                  slot[].handles[_MANI_ONE])


def _mani_hold(slot: _Slot, call: _Call, i: Int, handle: Int):
    slot[].handles[i] = handle
    slot[].handle_entry = call[].route.entry


def _mani_take(slot: _Slot, call: _Call, mut run: MRun, a: Int, i: Int) raises:
    """`mk_owner`: matrix a into fitted matrix i, on the side the fit left it."""
    var ex = run.export(a)
    slot[].scalars[_MANI_HEAD + 2 * i] = Float64(ex.rows)
    slot[].scalars[_MANI_HEAD + 2 * i + 1] = Float64(ex.cols)
    if ex.device >= 0:
        _mani_hold(slot, call, i, ex.device)
    else:
        swap(slot[].blocks[i], ex.words)  # transfer the field, leaving `ex` whole


def _mani_fitted(slot: _Slot, call: _Call, mut run: MRun, i: Int) raises -> Int:
    """`mk_fitted`: fitted matrix i as the RUN reads a fitted owner (never moved). Read under the store's lock: a
    concurrent query of the same state may be keeping a copy of this matrix (`_mani_keep`); a block once non-empty
    is never replaced, so the address read here stays valid while the state is held."""
    var lock = _STORE.lock_word()
    var device = -1
    var host = 0
    shared_slot_lock(lock)
    try:
        device = slot[].handles[i]
        host = Int(slot[].blocks[i].unsafe_ptr()) if len(slot[].blocks[i]) > 0 else 0
    finally:
        shared_slot_unlock(lock)
    if device < 0 and host == 0:
        raise Error("NotImplementedError: mojolearn: this " + _name(slot) + " does not hold fitted matrix " + String(i)
                    + " (an internal error; please report it)")
    return run.fit(MFitted(Int(slot[].scalars[_MANI_HEAD + 2 * i]), Int(slot[].scalars[_MANI_HEAD + 2 * i + 1]),
                           host, device, Int(slot[].words[3]), call[].route.entry, device >= 0))


def _mani_keep(slot: _Slot, call: _Call, mut run: MRun, a: Int, i: Int) raises:
    """`mk_keep`: the copies the RUN made of fitted matrix i for the side it
    is not on, kept for every later call. Under the store's lock (audit round 1): the old `mk_keep` wrote the
    owner with the GIL held, so two transforms of one model never kept at once ("a copy another thread kept first
    wins; ours goes back to the pool"); here the queries run with the GIL released. A copy not kept stays the RUN's
    and is freed at its close, as before."""
    var fi = run.mats[a].fitted
    if fi < 0:
        return
    var lock = _STORE.lock_word()
    shared_slot_lock(lock)
    try:
        if len(slot[].blocks[i]) == 0:
            var words = run.kept_host(fi)
            if len(words) > 0:
                slot[].blocks[i] = words^
        if slot[].handles[i] < 0:
            var handle = run.kept_device(fi)
            if handle >= 0:
                _mani_hold(slot, call, i, handle)
    finally:
        shared_slot_unlock(lock)


def _mani_keep_one(slot: _Slot, call: _Call, mut run: MRun) raises:
    """`mk_finish`: a device zero this RUN made is kept for the next call, under the store's lock (one per state:
    a zero another call kept first wins, ours is freed at the RUN's close, as the old `mk_finish` kept one per
    binding)."""
    if len(run.images) > 0 and run.images[0].dev_one_made and run.images[0].dev_one >= 0:
        var lock = _STORE.lock_word()
        shared_slot_lock(lock)
        try:
            if slot[].handles[_MANI_ONE] < 0:
                _mani_hold(slot, call, _MANI_ONE, run.images[0].dev_one)
                run.images[0].dev_one_made = False
        finally:
            shared_slot_unlock(lock)


def _mani_slot_out(call: _Call, mut run: MRun, a: Int, word: Int) raises:
    """Matrix `a` into the hand-off slot whose address word is `word` (lane w1042), as `_kit_slot_out`; the route's own
    image (0) alone copies device to device: a helper image of another mode has a store of its own."""
    var count = run.n(a)
    if count < 1:
        return
    if run.on_dev(a) and run.mats[a].image == 0:
        _ = run.hcall(0, XD_DEV_DOWNLOAD, [word], [run.did_of(a), count])
    else:
        member_handoff_write_view(call[].route, member_word_view(word, run.r(a), run.c(a)), run.addr(a))


def _mani_out(call: _Call, mut run: MRun, a: Int, estimator: String) raises:
    """`mk_out2` into the caller's buffer or hand-off slot: a device result comes down once, or not at all. A fit's own
    embedding asked with no dst (`_holds_fit_output`: a composition's step) goes into the caller's result list, or into
    the slot this fit makes (MEMBER_FIT_OUTPUT_SLOT)."""
    var made = MemberMadeSlot(call, run.r(a), run.c(a))
    if made.asked:
        if made.slot.given():
            _mani_slot_out(call, run, a, made.word())
        made.answer(call)
        return
    if _holds_fit_output(call):
        dense_f32_result(call[].result_sink, run.r(a), run.c(a), run.addr(a))
        return
    _dense(call[].dst, "the output buffer", estimator)
    if call[].dst.rows != run.r(a) or call[].dst.cols != run.c(a):
        raise Error("ValueError: the output buffer holds " + String(run.c(a)) + " values per row of X")
    if call[].dst.data < 0:  # (a hand-off slot's address word: `MemberHandedDst`)
        _mani_slot_out(call, run, a, call[].dst.data)
        return
    var count = run.n(a)
    if count > 0:
        var src = run.addr(a)
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=_F32P(unsafe_from_address=src),
                      count=count)


def _mani_x(call: _Call, mut run: MRun, k: Int, missing: Bool = False) raises -> Int:
    """`_mani_x`: the caller's X admitted into the kit (`from_snapshot`). Under a row index on the store route
    (THE RESIDENT ROUTE note): with a scope and a pin the fold is taken ON THE DEVICE and the fresh pool id is
    handed to the run (`adopt`: no upload; the run frees it at close unless the state keeps it, as Isomap keeps
    _fit_X); without a pin the fold gathered on the host cores goes up as the whole X did. Without an index
    (lane vdf-scope-neural4): on the store route with a scope and a pin the whole X is the scope's cached copy
    (put ONCE for every candidate of the search) and the run takes a device-to-device copy of it
    (`MRun.adopt_copy`: the cache keeps its own id, a state may keep the copy); otherwise the whole X goes up as
    before. `missing`: a NaN of X is a missing value (`_iso_missing`), and the distances' run tests X."""
    if call[].row_index.rows == 0 and not seq_rows_route(call[].route):
        return run.from_snapshot(k, call[].x.data, call[].x.rows, call[].x.cols, 2, "X", missing)
    var held = member_rows_open(call, 0, String("manifold"), String(XDECOMP_STORE_PREFIX))
    try:
        if held.x >= 0:
            return run.from_snapshot(k, held.x, held.n, held.d, 2, "X", missing)
        if held.taken < 0:
            # the scope cache's id (no row index): copied on the device, never handed over
            return run.adopt_copy(k, -(held.x + 1), held.n, held.d, "X")
        var m = run.adopt(k, held.taken, held.n, held.d, "X")
        held.taken = -1  # the run owns the fold's id from here (adopt raised before taking it, or took it)
        return m
    finally:
        seq_rows_close(call, held)


def _mani_width(width: Int, features: Int, estimator: String) raises:
    """Isomap / LocallyLinearEmbedding transform: an X of another width than the fit's is refused in the old door's
    words (bindings/manifold_lifecycle_native_door.mojo:299-309 `manifold_check_width`; the words of
    core/decomposition_member.mojo:708; old-python-core r2 F14). Before, `MRun.pdist` read the query's column count
    for both operands. One compare per transform call (the query's width as the run admitted it, so every route)."""
    if width != features:
        raise Error("X has " + String(width) + " features, but " + estimator + " is expecting " + String(features)
                    + " features as input.")


def _mani_whole(call: _Call, estimator: String) raises:
    """The manifold kinds' index rule: a row index only on the store route (`_mani_x` reads it)."""
    if not seq_rows_route(call[].route):
        _whole(call, estimator)
    elif call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads every column of X (no column index)")


def _fit_mani_begin(slot: _Slot, call: _Call, estimator: String) raises:
    _fit_kit_begin(slot, call, estimator, True)
    _mani_whole(call, estimator)
    _mani_ready(slot)
    var count = _mani_count(slot)
    for _ in range(count):  # driver-loop: the kind's fitted matrices
        slot[].blocks.append(List[Float32]())
    slot[].scalars = List[Float64](length=_mani_scalars(slot), fill=0.0)


def _mani_tree_code(kind: Int, keywords: Bool, power: Float64) -> Int:
    """The tree's distance code of a manifold metric kind (x_decomp/mani_decomp_run.mojo: 0 and -1 euclidean, 1
    manhattan, 2 chebyshev, 3 minkowski; PAIRWISE_METRIC_BASE + a PD_* code, with `keywords` metric_params' values:
    cluster/neighbor_words.mojo `neighbor_pairwise_code`), -1 where no tree searches it (4 cosine, -2 precomputed)."""
    if kind == 0 or kind == -1:
        return DIST_L2_SQRT_EXPANDED
    if kind == 1:
        return DIST_L1
    if kind == 2:
        return DIST_LINF
    if kind == 3:
        return DIST_LP_UNEXPANDED
    return neighbor_pairwise_code(kind - PAIRWISE_METRIC_BASE, keywords, power)


def _iso_tree_word(words: List[Float64], word: Int) -> Int:
    """Isomap's algorithm word `word` as it runs: 'auto' (0) with mahalanobis' covariance 'V' is the ball tree, the search of
    scikit-learn's that takes a V (the schema refuses it with 'brute'); every other word is itself. Two compares a call."""
    var tail = _iso_tail(words)
    if word == 0 and len(words) > tail and Int(words[tail]) == MSPACE_FORM_COV:
        return NEIGHBOR_ALGORITHM_BALL_TREE
    return word


def _iso_tree_space(slot: _Slot, mut run: MRun, fitted: Int, power: Float64) raises:
    """The map of the metric's space made from metric_params' values and kept in the state's tree
    (cluster/tree_state.mojo `space`), its centre the first row of kit matrix `fitted`, the one row that comes to the host.
    Once per fit, or at a loaded model's first transform; a lock and a compare for every later one."""
    if slot[].tree.space_stands():
        return
    var space = metric_space_take_list(slot[].words, _iso_tail(slot[].words))
    var first = run.rows(fitted, 0, 1)
    metric_space_build(space, power, run.c(fitted), run.addr(first))
    slot[].tree.space_keep(space^)


def _mani_rows_word(call: _Call, mut run: MRun, k: Int, a: Int, given: Bool, mut held: HandedSlot) raises -> Int:
    """The address word a tree reads matrix `a`'s rows at (lane w997, audit w997a), nothing brought to the host for it on
    a GPU library:
      `given` (a is this call's X) and the call has no row index: the caller's own words, a host address, or the word
      of the slot a device step left X in;
      a matrix on the device (a fold taken there, a fitted matrix the fit left there): one device-to-device copy into a
      slot `held` makes and owns, whose word is answered (the kit's download writes a slot: x_decomp/resident.mojo
      `dev_download_run`). THE CALLER names `held` again after the tree's call;
      else the kit's host words."""
    if given and call[].row_index.rows == 0 and call[].x.data != 0:
        return call[].x.data
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if run.images[k].resident and run.on_dev(a) and member_handoff_route(call[].route):
            var word = held.make(call[].route, run.r(a), run.c(a))
            _ = run.hcall(k, XD_DEV_DOWNLOAD, [word], [run.device(k, a), run.n(a)])
            return word
    return run.addr(a)


def _iso_missing(metric: Int) -> Bool:
    """Isomap by 'nan_euclidean': X may hold NaN, a missing value, at fit and at transform, as scikit-learn's
    NearestNeighbors takes it; every other manifold kind tests X finite whatever its metric, as its reference does."""
    return metric == PAIRWISE_METRIC_BASE + PD_NAN_EUCLIDEAN


def _mani_asked(call: _Call, mut run: MRun, k: Int, x: Int, fitted: Int, metric: Int, power: Float64,
                words: List[Float64], tail: Int, missing: Bool = False) raises -> Int:
    """The distances of the rows of kit matrix `x` (this call's X) by a metric the kit has no kernel for (lane w1050):
    pairwise_distances' own run on this library's column (spatial/seam_pairwise.mojo), to each other (`fitted` -1) or to the
    rows of kit matrix `fitted`; a kit matrix. `metric` and `power` the class's metric words, `words` its NEW words, whose
    metric_params' values stand from `tail`. On a GPU library the rows are read and the distances left on the device: the
    run writes a slot owned here, which the kit takes by one device-to-device copy, waited, as a tree's answer
    (`_mani_tree_ask`). `missing` (`_iso_missing`): a pair of rows without a distance is infinitely far. Once per fit or
    transform that names such a metric."""
    var ask = pairwise_ask_of_words(words, metric, power, tail)
    ask.missing = Int(missing)
    if ask.form == MSPACE_FORM_COV:  # (Isomap's mahalanobis by its covariance: the distances weigh with the inverse)
        ask.values = metric_space_inverse(ask.values, ask.size, run.c(x))
        ask.form = MSPACE_FORM_VI
    var n = run.r(x)
    var d = run.c(x)
    var width = n if fitted < 0 else run.r(fitted)
    var rows_slot = HandedSlot()
    var fitted_slot = HandedSlot()
    var rows_word = _mani_rows_word(call, run, k, x, True, rows_slot)
    var fitted_word = 0 if fitted < 0 else _mani_rows_word(call, run, k, fitted, False, fitted_slot)
    var made = -1
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if run.images[k].resident and member_handoff_route(call[].route):
            var held = HandedSlot()
            var word = held.make(call[].route, n, width)
            if fitted < 0:
                seam_pairwise_rows(rows_word, n, d, 0, n, ask, word)
            else:
                seam_pairwise_between(rows_word, n, d, fitted_word, width, ask, word)
            made = run.dout(k, n, width)
            _ = run.hcall(k, XD_DEV_UPLOAD, [word], [run.did_of(made), n * width])
            _ = held^  # the kit's copy of it was waited for
    if made < 0:
        made = run.zeros(n, width)
        if fitted < 0:
            seam_pairwise_rows(rows_word, n, d, 0, n, ask, run.addr(made))
        else:
            seam_pairwise_between(rows_word, n, d, fitted_word, width, ask, run.addr(made))
    _ = rows_slot^  # the run that read them was waited for
    _ = fitted_slot^
    return mani_missing_far(run, k, made) if missing else made


def _mani_count_fits(words: _F64P, count: Int, own: Int) -> Bool:
    """Whether a manifold member's NEW words are its `own`, or those and the whole tail of its metric's values
    (core/pairwise_ask.mojo THE NEW WORDS)."""
    if count < own + PAIRWISE_TAIL_HEAD:
        return count == own
    return count == own + pairwise_tail_words(words[unsafe_offset=own], words[unsafe_offset=own + 1])


def _mani_given_distances(mut run: MRun, k: Int, m: Int, fitted: Int) raises -> Int:
    """Isomap's metric='precomputed': the call's X is the distances, refused in scikit-learn's words and order
    (NearestNeighbors): one below 0 (one reduction, one word read back), then a fit's matrix (`fitted` -1) that is not
    square, or a transform's whose columns are not the `fitted` training rows."""
    if run.at(run.reduce(k, m, SEL_MIN), 0) < 0.0:
        raise Error("ValueError: Negative values in data passed to X.")
    if fitted < 0 and run.r(m) != run.c(m):
        raise Error("ValueError: Precomputed matrix must be square. Input is a " + String(run.r(m)) + "x"
                    + String(run.c(m)) + " matrix.")
    if fitted >= 0 and run.c(m) != fitted:
        raise Error("ValueError: Precomputed metric requires shape (n_queries, n_indexed). Got (" + String(run.r(m))
                    + ", " + String(run.c(m)) + ") for " + String(fitted) + " indexed.")
    return m


def _iso_tail(words: List[Float64]) -> Int:
    """Where an Isomap's metric_params values stand in its NEW words: after the radius text."""
    return XDECOMP_ISOMAP_PARAM_COUNT + member_words_byte_slots(Int(words[11]))


def _mani_tree_ask(slot: _Slot, call: _Call, mut run: MRun, k: Int, estimator: String, word: Int, fitted: Int,
                   queries: Int, nn: Int, kind: Int, power: Float64,
                   radius: Float64 = -1.0) raises -> Tuple[Int, Int]:
    """THE NEIGHBOURS OF A TREE WORD (lane w749b; AGENTS.md part 2 "A name runs what it names"; Isomap and
    LocallyLinearEmbedding with neighbors_algorithm='kd_tree' / 'ball_tree': scikit-learn's
    `NearestNeighbors(algorithm=neighbors_algorithm)`), from the tree THE STATE HOLDS (lane w997: `slot.tree`,
    cluster/tree_state.mojo): a fit builds it over its rows, a transform walks it. The kit matrices `fitted` (the rows
    the tree is over) and `queries` (-1: a fit, each fitted row asks for its nearest OTHER rows). One query, on this
    library's column, through cluster/seam_neighbor_tree.mojo; scikit-learn's default leaf size, 30 (these estimators
    have no leaf_size). The fitted rows are handed over only for a build: a transform whose tree stands reads none of
    them (before, a GPU library's first transform brought them down, and every transform scanned them).

    The answer is the kit's own form:
      the `nn` nearest (`radius` below 0): two matrices nq x nn, the row numbers as exact floats and the distances
      (`MRun.graph_knn`'s); LocallyLinearEmbedding reads the row numbers only, and its distances are neither asked of
      the tree nor made (-1);
      Isomap(radius=...) (`radius` at least 0; `nn` is not read): no row numbers (-1) and the nq x n distances in THE
      DENSE FORM, positive infinity beyond the radius (cluster/neighbor_search.mojo `_tree_radius_dense`).
    A GPU library's answer STAYS ON THE DEVICE (OPEN_WORK E2 (1)): the tree writes each matrix into a slot OWNED HERE,
    and it becomes a device matrix of the kit by one device-to-device copy (the kit's upload reads a slot's word:
    x_decomp/device.mojo `_up_into`; it waits, so a slot is done with when it is named below and freed).

    A metric the tree does not search is refused as scikit-learn refuses it (cluster/neighbor_words.mojo
    `neighbor_tree_admit`). metric_params' values (a ball tree's seuclidean, mahalanobis and weighted minkowski) are a map
    of the rows the state keeps (`_iso_tree_space`): the tree's own body moves the rows and the queries by it, on the
    column. The rows are finite: the kit tested the call's X when it took it, and a loaded model's rows are tested before
    its first build. Once per fit or transform call."""
    var fit = queries < 0
    var lle = estimator == "LocallyLinearEmbedding"
    var by_radius = radius >= 0.0
    var n = run.r(fitted)
    var d = run.c(fitted)
    var nq = n if fit else run.r(queries)
    var keywords = not lle and kind >= PAIRWISE_METRIC_BASE and len(slot[].words) > _iso_tail(slot[].words)
    var code = _mani_tree_code(kind, keywords, power)
    var name = String("precomputed") if kind == -2 else String("cosine")
    if kind >= PAIRWISE_METRIC_BASE + PD_PRECOMPUTED:
        name = pd_metric_name(kind - PAIRWISE_METRIC_BASE)
    neighbor_tree_admit(estimator, word, code, name, power, keywords)
    if kind == PAIRWISE_METRIC_BASE + PD_HAVERSINE and d != 2:  # (the distance's own words, before the tree is built)
        raise Error("ValueError: Haversine distance only valid in 2 dimensions")
    if nq < 1 or n < 1 or (nn < 1 and not by_radius):
        raise Error(estimator + ": a nonempty two-dimensional input is required")
    if not by_radius and nn > (n - 1 if fit else n):
        raise Error("Expected n_neighbors <= n_samples_fit, but n_neighbors = " + String(nn) + ", n_samples_fit = "
                    + String(n) + ", n_samples = " + String(nq))
    if n > F32_INDEX_MAX:
        raise Error("mojolearn: internal error (please report it): a tree's row number does not fit the kit's float index")
    if code >= NEIGHBOR_CODE_MOVED:
        _iso_tree_space(slot, run, fitted, power)
    var rows_slot = HandedSlot()
    var query_slot = HandedSlot()
    var rows_word = 0
    if fit or not slot[].tree.answers(word, n, d, code, power):
        rows_word = _mani_rows_word(call, run, k, fitted, fit, rows_slot)
        if not fit and rows_word > 0 and not host_all_finite_f32(
                MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=rows_word), n * d):
            raise Error("X: input must be finite; NaN/inf are unsupported")
    var query_word = rows_word if fit else _mani_rows_word(call, run, k, queries, True, query_slot)
    var width = n if by_radius else nn
    var idx = -1
    var dst = -1
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if run.images[k].resident and member_handoff_route(call[].route):
            var idx_slot = HandedSlot()
            var dst_slot = HandedSlot()
            var idx_word = 0 if by_radius else idx_slot.make(call[].route, nq, width)
            var dst_word = 0 if lle else dst_slot.make(call[].route, nq, width)
            seam_neighbor_tree(slot[].tree, lle, word, rows_word, n, d, code, power, query_word, nq, nn, radius, fit,
                               dst_word, idx_word)
            _ = rows_slot^  # the tree's build and its query waited: their rows are read
            _ = query_slot^
            # (pool ids of image k, returned at the run's close as every `dout`)
            if idx_word < 0:
                idx = run.dout(k, nq, width)
                _ = run.hcall(k, XD_DEV_UPLOAD, [idx_word], [run.did_of(idx), nq * width])
            if dst_word < 0:
                dst = run.dout(k, nq, width)
                _ = run.hcall(k, XD_DEV_UPLOAD, [dst_word], [run.did_of(dst), nq * width])
            _ = idx_slot^  # each copy was waited for inside the kit's upload
            _ = dst_slot^
            return (idx, dst)
    # the search writes the kit's own matrices, the row numbers as the kit's float32 (audit w761: three lists, a cast on
    # the host's cores and two copies stood in between, on a GPU library too)
    if not by_radius:
        idx = run.zeros(nq, width)
    if not lle:
        dst = run.zeros(nq, width)
    var idx_at = run.addr(idx) if idx >= 0 else 0
    var dst_at = run.addr(dst) if dst >= 0 else 0
    seam_neighbor_tree(slot[].tree, lle, word, rows_word, n, d, code, power, query_word, nq, nn, radius, fit, dst_at,
                       idx_at)
    _ = rows_slot^
    _ = query_slot^
    return (idx, dst)


def _fit_iso(slot: _Slot, call: _Call) raises:
    """bindings/mani_decomp_native_door.mojo `_iso_fit` over the caller's X
    (`iso_fit_run`, the plan of `mani_iso_plan` from params [4 .. 8]);
    fit_output TRANSFORM = fit_transform's embedding_. The door's UserWarning
    for a disconnected graph is raised at PACK (scalars[3] = components)."""
    var estimator = String("Isomap")
    _fit_mani_begin(slot, call, estimator)
    var plan = IsoPlan()
    plan.kind = Int(slot[].words[5])
    plan.pw = slot[].words[6]
    plan.topk = slot[].words[7] == 1.0
    plan.arpack = slot[].words[7] == 2.0
    plan.eig_tol = fit_option(call, _MANI_FIT_OPTION_TOL)
    plan.eig_max_iter = Int(fit_option(call, _MANI_FIT_OPTION_MAX_ITER))
    plan.nc = Int(slot[].words[8])
    if slot[].words[9] != 0.0:
        # A radius model (lane mf-nbr6): `mani_iso_plan`'s radius words.
        plan.use_radius = True
        plan.radius = slot[].words[10]
    else:
        plan.nn = Int(slot[].words[4])
    var run = MRun()
    try:
        var k = run.image(_mani_image(slot, call))
        var missing = _iso_missing(plan.kind)
        var m = _mani_x(call, run, k, missing)
        var rows = run.r(m)
        var features = run.c(m)
        var tree_word = _iso_tree_word(slot[].words, Int(slot[].words[XDECOMP_ISOMAP_ALGORITHM_WORD]))
        if tree_word >= NEIGHBOR_ALGORITHM_KD_TREE:
            # lane w749b: neighbors_algorithm='kd_tree' / 'ball_tree' (NEW word 12: 2 / 3): the fit's neighbours are
            # that tree's (`_mani_tree_ask`); one compare per fit for 'auto' and 'brute', whose fit is the call it was
            # lane w997: the fit's tree stays in the state for its transforms, and a radius model is served
            # (scikit-learn's `radius_neighbors_graph(nbrs_, radius, mode='distance')`; it was refused: "no entry for a
            # tree's radius lists yet"): ONE radius query of the tree gives the rows x rows distances cut at the radius,
            # and the graph stage reads them where it read all the pairwise distances (x_decomp/graph_cells.mojo
            # `radius_cell`: a row is not its own neighbour, a zero distance keeps its edge)
            if not plan.use_radius and plan.nn >= rows:
                raise Error("Expected n_neighbors <= n_samples_fit, but n_neighbors = " + String(plan.nn + 1)
                            + ", n_samples_fit = " + String(rows) + ", n_samples = " + String(rows))
            var given = _mani_tree_ask(slot, call, run, k, estimator, tree_word, m, -1, plan.nn, plan.kind, plan.pw,
                                       plan.radius if plan.use_radius else -1.0)
            plan.given_idx = given[0]
            plan.given_dst = given[1]
        else:
            slot[].tree.ran_brute()
        # lane w1050: a metric of pairwise_distances the kit has no kernel for, or the caller's own distances; one compare a
        # fit for every other metric (after the tree's words, which refuse a metric no tree searches)
        if plan.kind == PAIRWISE_METRIC_BASE + PD_PRECOMPUTED:
            plan.all_dst = _mani_given_distances(run, k, m, -1)
        elif plan.kind >= PAIRWISE_METRIC_BASE:
            plan.all_dst = _mani_asked(call, run, k, m, -1, plan.kind, plan.pw, slot[].words, _iso_tail(slot[].words),
                                       missing)
        var fit = iso_fit_run(run, k, m, plan)
        var nc = run.c(fit.em)
        if call[].fit_output == MEMBER_OP_TRANSFORM:
            _mani_out(call, run, fit.em, estimator)
        # The old PACK's two `mk_out2` (dist_matrix_, embedding_) came first and MOVED d and em to the host (one
        # download each; their device copies went back at the RUN's close); its `mk_owner`s then took the rest on the
        # side the fit left them (a device matrix's pool id, no download). The same here (audit round 1, D1); a
        # second `addr` of a moved matrix is free.
        _ = run.addr(fit.d)
        _ = run.addr(fit.em)
        _mani_take(slot, call, run, fit.d, _ISO_D)
        _mani_take(slot, call, run, fit.col, _ISO_COL)
        _mani_take(slot, call, run, fit.allm, _ISO_ALL)
        _mani_take(slot, call, run, fit.w, _ISO_W)
        _mani_take(slot, call, run, fit.v, _ISO_V)
        _mani_take(slot, call, run, fit.em, _ISO_EM)
        _mani_take(slot, call, run, fit.kc, _ISO_KC)
        _mani_take(slot, call, run, fit.iv, _ISO_IV)
        _mani_take(slot, call, run, m, _ISO_FITX)
        slot[].scalars[0] = Float64(rows)
        slot[].scalars[1] = Float64(features)
        slot[].scalars[2] = Float64(nc)
        slot[].scalars[3] = Float64(fit.components)
        slot[].count = nc
        slot[].features = features
        slot[].fitted = True
        _mani_keep_one(slot, call, run)
    finally:
        run.close()


def _query_iso(slot: _Slot, call: _Call) raises:
    """`_iso_transform`: the embedding of the caller's rows (n_neighbors
    models; a radius model reads its radius and the radius text its
    refusal names, lane mf-nbr6). Wave 4i: a caller's `call.params` (the
    kind's words, any radius text) gives `_knn` [4], `_kind` [5], `_pw` [6]
    and the radius words [9 .. 11] read now, as the public door read them per
    call (a set_params of radius takes effect with no import); 0: the NEW
    words, every existing caller unchanged. XDECOMP_ISO_RECON: the
    reconstruction error instead (`_query_iso_recon`)."""
    var estimator = String("Isomap")
    if not slot[].fitted:
        _not_fitted("Isomap")
    if (call[].flags & XDECOMP_ISO_RECON) != 0:
        _query_iso_recon(slot, call)
        return
    _mani_whole(call, estimator)
    _dense(call[].x, "X", estimator)
    _mani_ready(slot)
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    if call[].param_count != 0:
        if call[].param_count < XDECOMP_ISOMAP_PARAM_COUNT or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an Isomap query takes the kind's words and its radius text")
        w = _F64P(unsafe_from_address=call[].params)
        if not _mani_count_fits(w, call[].param_count,
                                XDECOMP_ISOMAP_PARAM_COUNT + member_words_byte_slots(Int(w[unsafe_offset=11]))):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an Isomap query takes the kind's words, its radius text and its metric's values")
    var run = MRun()
    try:
        var k = run.image(_mani_image(slot, call))
        var kind = Int(w[unsafe_offset=5])
        var missing = _iso_missing(kind)
        var q = _mani_x(call, run, k, missing)
        var st = IsoState()
        if kind == PAIRWISE_METRIC_BASE + PD_PRECOMPUTED:
            st.all_dst = _mani_given_distances(run, k, q, slot[].features)
        _mani_width(run.c(q), slot[].features, estimator)
        st.fit_x = _mani_fitted(slot, call, run, _ISO_FITX)
        st.d = _mani_fitted(slot, call, run, _ISO_D)
        st.col = _mani_fitted(slot, call, run, _ISO_COL)
        st.allm = _mani_fitted(slot, call, run, _ISO_ALL)
        if w[unsafe_offset=9] != 0.0:
            st.radius = w[unsafe_offset=10]
            st.radius_text = member_words_take_text(Int(w), XDECOMP_ISOMAP_PARAM_COUNT, Int(w[unsafe_offset=11]))
        else:
            st.knn = Int(w[unsafe_offset=4])
        st.kind = Int(w[unsafe_offset=5])
        st.pw = w[unsafe_offset=6]
        st.iv = _mani_fitted(slot, call, run, _ISO_IV)
        var tree_word = _iso_tree_word(slot[].words, Int(w[unsafe_offset=XDECOMP_ISOMAP_ALGORITHM_WORD]))
        if tree_word >= NEIGHBOR_ALGORITHM_KD_TREE:
            # lane w749b: a tree word's transform takes the queries' neighbours from that tree (`_mani_tree_ask`); one
            # compare per call for 'auto' and 'brute'. lane w997: the tree is the one the fit built, which the state
            # holds (built here only when none stands: a loaded model's first transform), and a radius model is served:
            # its distances come cut at the radius and the radius transform reads them where it read all of them,
            # refusing a query with no fitted row in reach in its own words (x_decomp/mani_decomp_run.mojo)
            var given = _mani_tree_ask(slot, call, run, k, estimator, tree_word, st.fit_x, q, st.knn, st.kind, st.pw,
                                       st.radius if st.knn < 0 else -1.0)
            st.given_idx = given[0]
            st.given_dst = given[1]
        else:
            slot[].tree.ran_brute()
            # (lane w1050: as the fit; the state's own words hold the metric's values; 'precomputed' was read above)
            if st.kind >= PAIRWISE_METRIC_BASE and st.all_dst < 0:
                st.all_dst = _mani_asked(call, run, k, q, st.fit_x, st.kind, st.pw, slot[].words, _iso_tail(slot[].words),
                                         missing)
        var out = iso_transform_run(run, k, q, st)
        _mani_out(call, run, out, estimator)
        _mani_keep(slot, call, run, st.fit_x, _ISO_FITX)
        _mani_keep(slot, call, run, st.d, _ISO_D)
        _mani_keep(slot, call, run, st.col, _ISO_COL)
        _mani_keep(slot, call, run, st.allm, _ISO_ALL)
        _mani_keep(slot, call, run, st.iv, _ISO_IV)
        _mani_keep_one(slot, call, run)
    finally:
        run.close()


def _query_iso_recon(slot: _Slot, call: _Call) raises:
    """XDECOMP_ISO_RECON: `_iso_reconstruction_error`'s RUN over the state's _Kc and eigenvalues_m_ (the copies
    the RUN makes for the other side kept, as `mk_keep`); one Float64 to `call.dst.data`."""
    if call[].dst.data == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an Isomap reconstruction error is written to dst, which is NULL")
    _F64P(unsafe_from_address=call[].dst.data)[unsafe_offset=0] = _iso_reconstruction_error(slot, call)


#: Isomap's `reconstruction_error()` as a schema SCORE query (lane P3-M-XDEC; core/schema/xdecomp.json): the scalar
#: in `call.value`, no X.
comptime _ISO_QUERY_RECONSTRUCTION = 1


def _iso_reconstruction_error(slot: _Slot, call: _Call) raises -> Float64:
    """THE ONE BODY of Isomap's reconstruction error (the public door's XDECOMP_ISO_RECON transform and the schema's
    SCORE query): `iso_reconstruction_error_run` over the state's _Kc and eigenvalues_m_ (kept as `mk_keep`)."""
    if not slot[].fitted:
        _not_fitted(_name(slot))
    _mani_ready(slot)
    var run = MRun()
    var error = Float64(0.0)
    try:
        var k = run.image(_mani_image(slot, call))
        var kc = _mani_fitted(slot, call, run, _ISO_KC)
        var values = _mani_fitted(slot, call, run, _ISO_W)
        error = iso_reconstruction_error_run(run, k, kc, values)
        _mani_keep(slot, call, run, kc, _ISO_KC)
        _mani_keep(slot, call, run, values, _ISO_W)
        _mani_keep_one(slot, call, run)
    finally:
        run.close()
    return error


def _fit_lle(slot: _Slot, call: _Call) raises:
    """bindings/mani_decomp_native_door.mojo `_lle_fit` over the caller's X
    (`lle_fit_run` with the plan of `mani_lle_plan` from params [4 .. 11];
    the helper image is the route's own or `route.second`, words [12 ..
    14]); fit_output
    TRANSFORM = fit_transform's embedding_. The n-dependent refusals are the
    door's words; a refused subspace iteration prints its numbers with
    Mojo's float format (the door formats them with Python's '.3g')."""
    var estimator = String("LocallyLinearEmbedding")
    _fit_mani_begin(slot, call, estimator)
    var plan = LlePlan()
    plan.method = Int(slot[].words[4])
    plan.nn = Int(slot[].words[5])
    plan.nc = Int(slot[].words[6])
    plan.reg = slot[].words[7]
    plan.tol = slot[].words[XDECOMP_LLE_MODIFIED_TOL_WORD if plan.method == LLE_MODIFIED else 8]
    plan.auto_solver = slot[].words[9] == 1.0
    plan.arpack = slot[].words[9] == 2.0
    plan.eig_tol = fit_option(call, _MANI_FIT_OPTION_TOL)
    plan.max_iter = Int(slot[].words[10])
    plan.seed = Int(slot[].words[11])
    var run = MRun()
    try:
        var k = run.image(_mani_image(slot, call))
        # The helper image `_lle_fit` runs the dense solve on (`hk`, the
        # default mode's binding): the route's own image, or `route.second`
        # with its words [12 .. 14] (lane mf-nbr6).
        var hk = k
        if slot[].words[XDECOMP_LLE_HELPER_WORD] >= 0.0 and call[].route.has_second:
            hk = run.image(MImage(call[].route.second, Int(slot[].words[XDECOMP_LLE_HELPER_WORD + 2]),
                                  Int(slot[].words[XDECOMP_LLE_HELPER_WORD]),
                                  slot[].words[XDECOMP_LLE_HELPER_WORD + 1] != 0.0, -1))
        elif slot[].words[XDECOMP_LLE_HELPER_WORD] >= 0.0:
            raise Error("mojolearn: internal error (please report it): a LocallyLinearEmbedding member's helper image needs the route's second entry")
        var m = _mani_x(call, run, k)
        var n = run.r(m)
        var features = run.c(m)
        var nn = plan.nn
        var nc = plan.nc
        if nn >= n:
            raise Error("Expected n_neighbors < n_samples, but n_samples = " + String(n) + ", n_neighbors = "
                        + String(nn))
        if plan.method == LLE_HESSIAN and nn <= nc + nc * (nc + 1) // 2:
            raise Error("for method='hessian', n_neighbors must be greater than "
                        + "[n_components * (n_components + 3) / 2]")
        if plan.method == LLE_MODIFIED and nn < nc:
            raise Error("modified LLE requires n_neighbors >= n_components")
        var tree_word = Int(slot[].words[XDECOMP_LLE_ALGORITHM_WORD])
        if tree_word >= NEIGHBOR_ALGORITHM_KD_TREE:
            # lane w749b: neighbors_algorithm='kd_tree' / 'ball_tree' (NEW word 15: 2 / 3): the fit's neighbours are
            # that tree's (`_mani_tree_ask`, euclidean); one compare per fit for 'auto' and 'brute'
            # (lane w997: the tree stays in the state for its transforms)
            var given = _mani_tree_ask(slot, call, run, k, estimator, tree_word, m, -1, nn, 0, 2.0)
            plan.given_idx = given[0]
        else:
            slot[].tree.ran_brute()
        var fit = lle_fit_run(run, k, hk, m, plan)
        if fit.refusal == 1:
            raise Error("RuntimeError: LocallyLinearEmbedding: the shift-invert subspace iteration did not settle in "
                        + String(plan.max_iter) + " iterations (last subspace change " + String(fit.change)
                        + "); pass eigen_solver='dense' for the full SVD. "
                        + "An unconverged embedding is not returned as if it were one.")
        if fit.refusal == 2:
            var norms = String("[")
            for i in range(len(fit.norms)):  # driver-loop: the refusal lists each column's squared norm (n_components)
                if i > 0:
                    norms += ", "
                norms += String(fit.norms[i])
            raise Error("RuntimeError: LocallyLinearEmbedding: the shift-invert subspace iteration returned columns of "
                        + "squared norm " + norms + "] (not unit); pass eigen_solver='dense' for the full SVD.")
        var width = run.c(fit.em)
        if call[].fit_output == MEMBER_OP_TRANSFORM:
            _mani_out(call, run, fit.em, estimator)
        # The old PACK's `mk_out2` (embedding_) MOVED em to the host first; `mk_owner(m)` took X on its side (audit
        # round 1, D1). A second `addr` of a moved matrix is free.
        _ = run.addr(fit.em)
        _mani_take(slot, call, run, fit.em, _LLE_EM)
        _mani_take(slot, call, run, m, _LLE_FITX)
        slot[].scalars[0] = Float64(n)
        slot[].scalars[1] = Float64(features)
        slot[].scalars[2] = Float64(width)
        slot[].scalars[3] = fit.reconstruction_error
        slot[].count = width
        slot[].features = features
        slot[].fitted = True
        _mani_keep_one(slot, call, run)
    finally:
        run.close()


def _fit_mds(slot: _Slot, call: _Call) raises:
    """Lane mf-member8: bindings/mani_decomp_native_door.mojo `_mds_fit` over
    the caller's X: the dissimilarities (`mds_dissimilarity_run`), then the
    SMACOF starts (`mds_fit_run`) with the plan its UNPACK resolved (params
    [4 .. 13]); fit_output TRANSFORM = fit_transform's embedding_. The
    state keeps dissimilarity_matrix_ and embedding_ (n_iter_ is the last
    scalar word)."""
    var estimator = String("MDS")
    _fit_mani_begin(slot, call, estimator)
    var plan = MdsPlan()
    plan.metric = Int(slot[].words[4])
    plan.pw = slot[].words[5]
    plan.metric_mds = slot[].words[6] != 0.0
    plan.norm = slot[].words[7] != 0.0
    plan.nc = Int(slot[].words[8])
    plan.init = Int(slot[].words[9])
    if (call[].flags & XDECOMP_MDS_INIT_LENT) != 0:
        _dense(call[].y, "the lent init", estimator)
        plan.init = MDS_INIT_ARRAY
        plan.init_address = call[].y.data
        plan.init_rows = call[].y.rows
        plan.init_cols = call[].y.cols
        plan.init_ndim = 2
    elif (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].param_count >= 3 and call[].params:
        # THE FIT KEYWORD `init` (lane P3-M-XDEC; `MDS.fit(X, init=...)` on the C library and the Mojo API): the
        # schema packs the array as matrix_words 0 into the fit's option words ([0] given, [1] rows, [2] cols, its
        # float32 values from word 3), read in place as the lent init is (no copy); None (given 0): NEW word [9]
        var o = _F64P(unsafe_from_address=call[].params)
        if o[unsafe_offset=0] != 0.0:
            var rows = Int(o[unsafe_offset=1])
            var cols = Int(o[unsafe_offset=2])
            if 3 + member_words_f32_slots(rows * cols) > call[].param_count:
                raise Error("mojolearn: internal error (please report it): an MDS fit's option words hold the init array after its three header words")
            plan.init = MDS_INIT_ARRAY
            plan.init_address = call[].params + 8 * 3
            plan.init_rows = rows
            plan.init_cols = cols
            plan.init_ndim = 2
    plan.restarts = Int(slot[].words[10])
    plan.seed = Int(slot[].words[11])
    plan.max_iter = Int(slot[].words[12])
    plan.eps = slot[].words[13]
    # store_history (lane w530-t11b): NEW word 14, read once per fit (after `_fit_mani_begin`'s clear); one row
    # [stress] a SMACOF iteration of every start (max_iter rows a start), each start closed by end_group, the start
    # column added after the solve (finish_groups)
    plan.history = _history_begin(slot, slot[].words[14] != 0.0, 1,
                                  max(plan.max_iter, 1) * max(plan.restarts, 1))
    var run = MRun()
    try:
        var k = run.image(_mani_image(slot, call))
        var m = _mani_x(call, run, k)
        var rows = run.r(m)
        var features = run.c(m)
        # lane w1050: a metric the kit has no kernel for: pairwise_distances' own run; one compare a fit for the others
        var dis = _mani_asked(call, run, k, m, -1, plan.metric, plan.pw, slot[].words, XDECOMP_MDS_PARAM_COUNT) if (
            plan.metric >= PAIRWISE_METRIC_BASE) else mds_dissimilarity_run(run, k, m, plan)
        var got = mds_fit_run(run, k, dis, plan)
        if plan.history != 0:
            slot[].history.finish_groups(0)  # the start column (0-based), once per fit that asked
        var em = got[0]
        var nc = run.c(em)
        if call[].fit_output == MEMBER_OP_TRANSFORM:
            _mani_out(call, run, em, estimator)
        # The old door's PACK (`mk_out2` of both, then `mk_finish`): each matrix on the host once (a host one: no
        # work), so no device copy outlives the fit; MDS has no query that would read one (audit lane A5, wave 5:
        # the state kept both device copies until an export or its free, the meta callers' states for their life)
        _ = run.addr(dis)
        _ = run.addr(em)
        _mani_take(slot, call, run, dis, _MDS_DIS)
        _mani_take(slot, call, run, em, _MDS_EM)
        slot[].scalars[0] = Float64(rows)
        slot[].scalars[1] = Float64(features)
        slot[].scalars[2] = Float64(nc)
        slot[].scalars[3] = got[1]
        slot[].scalars[_mani_scalars(slot) - 1] = Float64(got[2])
        slot[].count = nc
        slot[].features = features
        slot[].fitted = True
        _mani_keep_one(slot, call, run)
    finally:
        run.close()


def _fit_cmds(slot: _Slot, call: _Call) raises:
    """ClassicalMDS (wave 5): bindings/mani_decomp_native_door.mojo `_cmds_fit`'s RUN, moved unchanged: the
    caller's X into the image's kit, then `cmds_core` (the dissimilarities, the double centring, the eigen solve)
    with the metric code [4], power [5] and n_components [6] its UNPACK read; fit_output TRANSFORM =
    fit_transform's embedding_. The state keeps dissimilarity_matrix_, eigenvalues_ and embedding_ as HOST words:
    the door's PACK published each through `mk_out` (`run.addr`: a device matrix downloaded once, it moves), and
    its `mk_owner` of embedding_m_ then took the host words, so no device copy outlived the fit. The same three
    downloads here, before the takes (ClassicalMDS has no query to read a device copy)."""
    var estimator = String("ClassicalMDS")
    _fit_mani_begin(slot, call, estimator)
    var run = MRun()
    try:
        var k = run.image(_mani_image(slot, call))
        var m = _mani_x(call, run, k)
        var rows = run.r(m)
        var features = run.c(m)
        var metric = Int(slot[].words[4])
        if metric >= PAIRWISE_METRIC_BASE:
            # lane w1050: a metric the kit has no kernel for: pairwise_distances' own run, read as a precomputed matrix
            m = _mani_asked(call, run, k, m, -1, metric, slot[].words[5], slot[].words, XDECOMP_CMDS_PARAM_COUNT)
            metric = MANI_METRIC_PRECOMPUTED
        elif metric == MANI_METRIC_PRECOMPUTED:
            mani_refuse_asymmetric(run, k, m)
        var got = cmds_core(run, k, m, metric, slot[].words[5], Int(slot[].words[6]))
        var nc = run.c(got[2])
        if call[].fit_output == MEMBER_OP_TRANSFORM:
            _mani_out(call, run, got[2], estimator)
        # the door's `mk_out2` / `mk_out` / `mk_out2` order: each matrix on the host once (a host one: no work)
        _ = run.addr(got[0])
        _ = run.addr(got[1])
        _ = run.addr(got[2])
        _mani_take(slot, call, run, got[0], _CMDS_DIS)
        _mani_take(slot, call, run, got[1], _CMDS_VALUES)
        _mani_take(slot, call, run, got[2], _CMDS_EM)
        slot[].scalars[0] = Float64(rows)
        slot[].scalars[1] = Float64(features)
        slot[].scalars[2] = Float64(nc)
        slot[].count = nc
        slot[].features = features
        slot[].fitted = True
        _mani_keep_one(slot, call, run)
    finally:
        run.close()


def _query_lle(slot: _Slot, call: _Call) raises:
    """`_lle_transform`: barycentric weights of the caller's rows over their
    training neighbors, applied to embedding_ (n_neighbors params [5], reg
    params [7]; wave 4h: a caller's `call.params` of the kind's word count
    gives them per call, as the public door read `_knn` and `reg` per call;
    0: the NEW words, every existing caller unchanged)."""
    var estimator = String("LocallyLinearEmbedding")
    if not slot[].fitted:
        _not_fitted("LocallyLinearEmbedding")
    _mani_whole(call, estimator)
    _dense(call[].x, "X", estimator)
    _mani_ready(slot)
    var settings = _kit_words(slot, call)
    var run = MRun()
    try:
        var k = run.image(_mani_image(slot, call))
        var q = _mani_x(call, run, k)
        _mani_width(run.c(q), slot[].features, estimator)
        var fit_x = _mani_fitted(slot, call, run, _LLE_FITX)
        var em = _mani_fitted(slot, call, run, _LLE_EM)
        var given_idx = -1
        var tree_word = Int(settings[unsafe_offset=XDECOMP_LLE_ALGORITHM_WORD])
        if tree_word >= NEIGHBOR_ALGORITHM_KD_TREE:
            # lane w749b: a tree word's transform takes the queries' neighbours from that tree, the state's
            # (`_mani_tree_ask`); one compare per call for 'auto' and 'brute'
            var given = _mani_tree_ask(slot, call, run, k, estimator, tree_word, fit_x, q,
                                       Int(settings[unsafe_offset=5]), 0, 2.0)
            given_idx = given[0]
        else:
            slot[].tree.ran_brute()
        var out = lle_transform_run(run, k, q, fit_x, em, Int(settings[unsafe_offset=5]), settings[unsafe_offset=7], given_idx)
        _mani_out(call, run, out, estimator)
        _mani_keep(slot, call, run, fit_x, _LLE_FITX)
        _mani_keep(slot, call, run, em, _LLE_EM)
        _mani_keep_one(slot, call, run)
    finally:
        run.close()


def _mani_download(slot: _Slot, call: _Call, i: Int) raises:
    """A device-only fitted matrix's host words, downloaded once and kept. (An MDS or ClassicalMDS state never has
    one: their fits leave both matrices on the host, as the old doors' PACK did; audit lane A5, wave 5, which
    removed the export-time release of MDS device copies that this made unreachable.)"""
    var run = MRun()
    try:
        _ = run.image(_mani_image(slot, call))
        var a = _mani_fitted(slot, call, run, i)
        _ = run.addr(a)
        _mani_keep(slot, call, run, a, i)
    finally:
        run.close()


def _export_mani(slot: _Slot, call: _Call) raises:
    """Blocks: scalars ([n, features, n_components, components or
    reconstruction_error], then (rows, cols) per matrix), then the matrices
    in kind order (Isomap: d, col, allm, w, v, em, kc, iv, fit_x; LLE: em,
    fit_x) as host float32 (a device-only one comes down once). A state made
    by IMPORT holds only what its transform reads: the others answer an
    empty view."""
    var count = _mani_count(slot)
    _mani_ready(slot)
    var block = call[].block
    # lane w530-t11b: MDS's kept history (store_history) is the walk's last block, after the matrices
    var held = count + 1 + history_walk_count(slot[].history)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= held:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else (
            MEMBER_BLOCK_HISTORY if block == count + 1 else XDECOMP_BLOCK_COMPONENTS + block - 1)
    if block == MEMBER_BLOCK_HISTORY:
        _export_history(slot, call, held)
        return
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block >= XDECOMP_BLOCK_COMPONENTS and block < XDECOMP_BLOCK_COMPONENTS + count:
        var i = block - XDECOMP_BLOCK_COMPONENTS
        var rows = Int(slot[].scalars[_MANI_HEAD + 2 * i])
        var cols = Int(slot[].scalars[_MANI_HEAD + 2 * i + 1])
        if ((call[].flags & XDECOMP_MANI_EXPORT_DEVICE) != 0 and len(slot[].blocks[i]) == 0
                and slot[].handles[i] >= 0):
            # the pool id itself (no download): the caller's view of a device-only matrix
            call[].dst = MemberMatrix(slot[].handles[i], rows, cols)
            call[].dst.home = MEMBER_HOME_DEVICE
            call[].block = block
            call[].out_cols = held
            return
        if len(slot[].blocks[i]) == 0 and slot[].handles[i] >= 0:
            _mani_download(slot, call, i)
        if len(slot[].blocks[i]) == 0:
            call[].dst = MemberMatrix(0, 0, cols)
        else:
            call[].dst = MemberMatrix(_address(slot, i), rows, cols)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = held


def _import_mani(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    var count = _mani_count(slot)
    var wanted = _mani_scalars(slot)
    _mani_ready(slot)
    if slot[].fitted or len(slot[].blocks) != count:
        slot[].clear()
        for _ in range(count):  # driver-loop: the kind's fitted matrices
            slot[].blocks.append(List[Float32]())
    var block = call[].block
    if block == MEMBER_BLOCK_HISTORY:
        history_import(slot[].history, call)  # MDS's saved history, the walk's last block (lane w530-t11b)
    elif block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != wanted:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is " + String(wanted) + " host float64 words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=wanted, fill=0.0)
        for index in range(wanted):  # driver-loop: the fitted scalars and shapes
            slot[].scalars[index] = source[unsafe_offset=index]
    elif block >= XDECOMP_BLOCK_COMPONENTS and block < XDECOMP_BLOCK_COMPONENTS + count:
        var size = call[].x.rows * call[].x.cols
        var words = List[Float32](length=max(size, 1), fill=0.0)
        if size > 0:
            _dense(call[].x, "a fitted block", estimator)
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=size)
        slot[].blocks[block - XDECOMP_BLOCK_COMPONENTS] = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != wanted:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an " + estimator + " import needs its scalars block")
    for i in range(count):  # driver-loop: the kind's fitted matrices
        var cells = Int(slot[].scalars[_MANI_HEAD + 2 * i]) * Int(slot[].scalars[_MANI_HEAD + 2 * i + 1])
        if len(slot[].blocks[i]) > 0 and len(slot[].blocks[i]) != max(cells, 1):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an " + estimator + " fitted block does not match its shape")
    slot[].count = Int(slot[].scalars[2])
    slot[].features = Int(slot[].scalars[1])
    slot[].fitted = True


def _block_index(index: Int) raises -> Int:
    if index == 0:
        return MEMBER_BLOCK_SCALARS
    if index >= 1 and index <= 6:
        return XDECOMP_BLOCK_COMPONENTS + index - 1
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IncrementalPCA member has no fitted block index " + String(index))


# ---------------------------------------------------------------- AlternatingLeastSquares (kind 20)
# Audit lane A5, wave 5 second run: the old door's fit and its two queries (bindings/als_native_door.mojo `als_fit`,
# `als_query`, `_fitted`, `_topn_pack`; recoverable at the parent of the switch commit), moved. The kit is the
# call's own (opened and closed inside each member call, as the door's per call): a query's result lives in it for
# that call only, and each output word is written once from it into the caller's final store.

comptime _ALS_UNIT = 2   # the handle slot of the kept unit-normalised item factors (similar_items)
comptime _ALS_UNIT_USERS = 3   # and of the users' (similar_users)
comptime _ALS_HEAD = 6   # scalars before the recorded losses
#: Scalars head (audit lane A5c, wave 6 second run): [0] n_users (0: the state holds no user_factors block: an
#: import made for similar_items, which reads item_factors only, as the old door), [1] n_items, [2] the user block's
#: width (0 with no user block), [3] iterations, [4] the sweep loop's nanoseconds, [5] the item block's width (a
#: fitted state: both widths are `factors`; an imported one keeps each field's own width, as the old door read each
#: field per call), then the recorded losses.
comptime _ALS_ITEM_WIDTH = 5


def _fit_als(slot: _Slot, call: _Call) raises:
    """The old `als_fit`'s RUN: `als_fit_run` over the borrowed user_items (the caller admitted it as the door did
    and releases the GIL), then each factor matrix copied once from the kit into the state (the door's one
    publishing copy per factor array; the public arrays are views of these blocks)."""
    var estimator = String("AlternatingLeastSquares")
    if slot[].words[10] != 0.0 or member_csr_given(call[].x):
        _fit_als_listed(slot, call, estimator)
        return
    _fit_kit_begin(slot, call, estimator)
    var n = call[].x.rows
    var m = call[].x.cols
    var words = AlsFitWords(slot[].words[1] != 0.0, slot[].words[2], Int(slot[].words[3]), Int(slot[].words[4]),
                            slot[].words[5] != 0.0, Int(slot[].words[6]), Int(slot[].words[7]),
                            slot[].words[8] != 0.0, slot[].words[9])
    var held = _rows(call, estimator)  # the host's words, or a pool id: a lent user_items (lane w928), a scope's copy
    var kit = _kit(call)
    try:
        var r = _kit_x(kit, held)
        var losses = List[Float64]()
        var loop = FitLoop.empty()
        var factors = als_fit_run(kit, r, words, losses, loop)
        slot[].blocks.append(_kit_take(kit, factors[0]))
        slot[].blocks.append(_kit_take(kit, factors[1]))
        var scalars = List[Float64](length=_ALS_HEAD + len(losses), fill=0.0)
        scalars[0] = Float64(n)
        scalars[1] = Float64(m)
        scalars[2] = Float64(Int(slot[].words[4]))
        scalars[3] = Float64(loop.iterations)
        scalars[4] = Float64(loop.loop_ns)
        scalars[_ALS_ITEM_WIDTH] = Float64(Int(slot[].words[4]))
        for k in range(len(losses)):  # driver-loop: the recorded losses, once per fit
            scalars[_ALS_HEAD + k] = losses[k]
        slot[].scalars = scalars^
        slot[].count = n
        slot[].features = Int(slot[].words[4])
        slot[].fitted = True
        slot[].looped = True  # `fit_loop_` (XDECOMP_BLOCK_FIT_LOOP): words 3 and 4
    finally:
        kit.close()
        seq_rows_close(call, held)


def _fit_als_listed(slot: _Slot, call: _Call, estimator: String) raises:
    """The fit over the stored entries alone: of a sparse user_items, which is never made dense, and of ratings (feedback='explicit';
    a dense matrix' numbers that are not 0). The first rows are the dense fit's; the passes run behind one seam
    (recsys/als_estimator.mojo), which writes the factors over them in the state's own blocks."""
    _whole(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    var factors = Int(slot[].words[4])
    if factors < 1:
        raise Error("ValueError: " + estimator + ": factors must be at least 1, got " + String(factors))
    var sparse = member_csr_given(call[].x)
    if not sparse:
        _dense(call[].x, "X", estimator)
    _release(slot)
    slot[].clear()
    var n = call[].x.rows
    var m = call[].x.cols
    if n > 2147483647 // factors or m > 2147483647 // factors:
        raise Error("ValueError: " + estimator + ": the factors of " + String(n) + " users or " + String(m) + " items pass 2147483647 numbers")
    var seed = Int(slot[].words[3])
    var passes = max(Int(slot[].words[7]), 0)
    var told = slot[].words[8] != 0.0 and passes > 0
    var losses = List[Float32](length=max(passes, 1), fill=Float32(0))
    var weight = List[Float32](length=1, fill=Float32(1))
    var loop_ns = List[Int](length=1, fill=0)
    var kit = _kit(call)
    try:
        var users = als_first_rows(kit, n, factors, seed, 80)
        slot[].blocks.append(_kit_take(kit, users))
        var items = als_first_rows(kit, m, factors, seed, 81)
        slot[].blocks.append(_kit_take(kit, items))
    finally:
        kit.close()
    var at = call[].x.data
    var pool = -1
    var held = SeqRows(n, m, 0, 0)
    if not sparse:
        held = _rows(call, estimator)
        at = _host_x(held)
        pool = _pool_of(held)
    try:
        seam_als_listed(
            [at, _address(slot, 0), _address(slot, 1), Int(losses.unsafe_ptr()) if told else 0, Int(weight.unsafe_ptr()), Int(loop_ns.unsafe_ptr())],
            [call[].x.dtype if sparse else MEMBER_F32, n, m, factors, passes, Int(slot[].words[6]) if slot[].words[5] != 0.0 else 0,
             1 if slot[].words[10] != 0.0 else 0, pool, 0, 0],
            slot[].words[2], slot[].words[9])
    finally:
        if not sparse:
            seq_rows_close(call, held)
    var count = passes if told else 0
    var scalars = List[Float64](length=_ALS_HEAD + count, fill=0.0)
    scalars[0] = Float64(n)
    scalars[1] = Float64(m)
    scalars[2] = Float64(factors)
    scalars[3] = Float64(passes)
    scalars[4] = Float64(loop_ns[0])
    scalars[_ALS_ITEM_WIDTH] = Float64(factors)
    for k in range(count):  # small-loop(the recorded losses, once per fit)
        scalars[_ALS_HEAD + k] = Float64(losses[k]) / Float64(weight[0])
    slot[].scalars = scalars^
    slot[].count = n
    slot[].features = factors
    slot[].fitted = True
    slot[].looped = True


def _als_retest(slot: _Slot, k: Int, rows: Int, f: Int, name: String) raises:
    """MEMBER_STATE_UNTESTED: the old door's per-call admission of a factor array (`_fitted`: the kit door's
    `decomp_input`, its finite words), skipped for a block whose device copy the state keeps (the door's resident
    hit admitted nothing)."""
    if slot[].handles[k] >= 0:
        return
    if not host_all_finite_f32_strided(_address(slot, k), f * 4, 4, rows, f):
        raise Error(name + ": input must be finite; NaN/inf are unsupported")


def _als_unit(slot: _Slot, call: _Call, mut kit: DKit, of_users: Bool, untested: Bool) raises -> Int:
    """The items' factors, or the users', each row of length 1: the device copy an earlier query kept, else made here."""
    var rows = slot[].count if of_users else Int(slot[].scalars[1])
    var wide = slot[].features if of_users else Int(slot[].scalars[_ALS_ITEM_WIDTH])
    var kept = slot[].handles[_ALS_UNIT_USERS if of_users else _ALS_UNIT]
    if kept >= 0:
        return kit.add_device(kept, rows, wide)
    var k = 0 if of_users else 1
    if untested:
        _als_retest(slot, k, rows, wide, String("user_factors") if of_users else String("item_factors"))
    var factors = _kit_operand(slot, call, kit, k, rows, wide)
    return als_unit_run(kit, factors)


def _als_unit_kept(slot: _Slot, call: _Call, mut kit: DKit, unit: Int, of_users: Bool) raises:
    """Keeps `_als_unit`'s rows on the device for the next query, where this one made them (the door's `decomp_door_resident_keep`)."""
    var place = _ALS_UNIT_USERS if of_users else _ALS_UNIT
    if slot[].handles[place] < 0 and kit.resident and (call[].route.flags & XDECOMP_ROUTE_POOL) != 0:
        var handle = kit.release_device(unit)
        if handle >= 0 and _publish_handle(slot, place, handle, call[].route.entry) != handle:
            kit.allocations.append(handle)  # a concurrent first keep won: freed by this kit's close


def _query_als(slot: _Slot, call: _Call) raises:
    """recommend / similar_items / similar_users: the old `als_query` in its order over this call's kit, the top-N written once
    into the caller's two final stores (THE DESTINATION AS A TABLE OF STORE ADDRESSES); c in `call.out_cols`."""
    var estimator = String("AlternatingLeastSquares")
    if not slot[].fitted:
        _not_fitted(estimator)
    if call[].param_count != XDECOMP_ALS_QUERY_WORDS or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AlternatingLeastSquares query takes five words (the query, the id, N, the "
            + "liked-items filter, the filter_items row)")
    if call[].dst.data == 0 or call[].dst.dtype != MEMBER_I64 or call[].dst.rows * call[].dst.cols != 3:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AlternatingLeastSquares query's dst is the table of its two stores and capacity")
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    var similar = w[unsafe_offset=0] != 0.0
    var index = Int(w[unsafe_offset=1])
    var count = Int(w[unsafe_offset=2])
    var filter_row = Int(w[unsafe_offset=4])
    var table = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].dst.data)
    var users_n = slot[].count
    var items_n = Int(slot[].scalars[1])
    var f = slot[].features
    var fi = Int(slot[].scalars[_ALS_ITEM_WIDTH])
    var untested = (call[].flags & MEMBER_STATE_UNTESTED) != 0
    var kit = _kit(call)
    try:
        var top = AlsTop(0, -1, -1, -1)
        if not similar:
            # the door's `_fitted(user_factors)`, `_fitted(item_factors)`, then the user id's row check
            if users_n < 1:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this AlternatingLeastSquares state holds no user_factors block (an import "
                    + "for similar_items); the caller imports it before recommend")
            if untested:
                _als_retest(slot, 0, users_n, f, "user_factors")
            var users = _kit_operand(slot, call, kit, 0, users_n, f)
            if untested:
                _als_retest(slot, 1, items_n, fi, "item_factors")
            var items = _kit_operand(slot, call, kit, 1, items_n, fi)
            als_row_check(kit, users, index, "recommend", "userid", "users")
            # (N < 0 is refused by the caller in the door's words, with the caller's own value: `als_topn_run`
            # reads a negative N as none)
            var r = -1
            var skip_row = 0
            if w[unsafe_offset=3] != 0.0:
                _dense(call[].y, "user_items", estimator)
                r = kit.borrow(call[].y.data, call[].y.rows, call[].y.cols)
                skip_row = als_recommend_skip_row(kit, r, items, index)
            top = als_recommend_run(kit, users, items, index, count, r, skip_row, filter_row)
        else:
            var of_users = w[unsafe_offset=0] == 2.0
            var unit = _als_unit(slot, call, kit, of_users, untested)
            if of_users:
                als_row_check(kit, unit, index, "similar_users", "userid", "users")
            else:
                als_row_check(kit, unit, index, "similar_items", "itemid", "items")
            top = als_similar_run(kit, unit, index, count, filter_row)
            _als_unit_kept(slot, call, kit, unit, of_users)
        # PACK's one write per array (the door's `_topn_pack`), into the caller's stores
        var c = top.count
        if c > table[unsafe_offset=2]:
            raise Error("mojolearn: internal error (please report it): the AlternatingLeastSquares result exceeds its stores' capacity")
        if c > 0:
            if top.ids >= 0:
                decomp_f32_to_i32(kit.ptr(top.ids), MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=table[unsafe_offset=0]),
                                  c)
                kit.copy_out(top.values, table[unsafe_offset=1])
            else:
                unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=table[unsafe_offset=0]),
                              src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=kit.iaddr(top.order)),
                              count=c)
                unsafe_memcpy(dest=_F32P(unsafe_from_address=table[unsafe_offset=1]), src=kit.ptr(top.values), count=c)
        call[].out_cols = c
    finally:
        kit.close()


def _query_als_rows(slot: _Slot, call: _Call, similar: Bool, of_users: Bool, ids: List[Int], w: Int, user_items: MemberMatrix,
                    filter_row: Int) raises:
    """implicit's batch recommend / similar_items / similar_users (`of_users`): the query body of `_query_als` for every id at once (the
    requested factor rows gathered once, one product, one top-N of every row: x_decomp/als_run.mojo
    `als_recommend_rows_run` / `als_similar_rows_run`) into the state's rows x w lists. user_items (recommend, when
    the liked items are filtered): row i for id i when it has one row per id (implicit's form), else the id's own
    row of a matrix over the fitted users; refused otherwise. `filter_row`: the filter_items skip row's address
    (0: none). The ids were checked by the caller; the factors are re-tested where an untested state lends them."""
    var estimator = String("AlternatingLeastSquares")
    var users_n = slot[].count
    var items_n = Int(slot[].scalars[1])
    var f = slot[].features
    var fi = Int(slot[].scalars[_ALS_ITEM_WIDTH])
    var untested = (call[].flags & MEMBER_STATE_UNTESTED) != 0
    var k = len(ids)
    var ids_at = Int(slot[].als_ids.unsafe_ptr())
    var scores_at = Int(slot[].als_scores.unsafe_ptr())
    var kit = _kit(call)
    try:
        if not similar:
            if untested:
                _als_retest(slot, 0, users_n, f, "user_factors")
            var users = _kit_operand(slot, call, kit, 0, users_n, f)
            if untested:
                _als_retest(slot, 1, items_n, fi, "item_factors")
            var items = _kit_operand(slot, call, kit, 1, items_n, fi)
            var r = -1
            var skip_rows = List[Int]()
            if user_items.data != 0:
                _dense(user_items, "user_items", estimator)
                var rows = user_items.rows
                if user_items.cols != items_n:
                    raise Error("recommend: user_items of shape (" + String(rows) + ", " + String(user_items.cols)
                                + ") does not span the " + String(items_n) + " items")
                skip_rows.reserve(k)
                for i in range(k):  # the user_items row of each requested user (admission of the caller's ids)
                    if rows == k:
                        skip_rows.append(i)
                    elif 0 <= ids[i] and ids[i] < rows:
                        skip_rows.append(ids[i])
                    else:
                        raise Error("recommend: user_items of shape (" + String(rows) + ", "
                                    + String(user_items.cols) + ") has neither one row per userid (" + String(k)
                                    + ") nor a row for user " + String(ids[i]))
                r = kit.borrow(user_items.data, rows, user_items.cols)
            als_recommend_rows_run(kit, users, items, ids, w, r, skip_rows, filter_row, ids_at, scores_at)
        else:
            var unit = _als_unit(slot, call, kit, of_users, untested)
            als_similar_rows_run(kit, unit, ids, w, filter_row, ids_at, scores_at)
            _als_unit_kept(slot, call, kit, unit, of_users)
    finally:
        kit.close()


#: recommend / similar_items as schema queries (lane AUDIT-P3-M-XDEC; core/schema/xdecomp.json
#: AlternatingLeastSquares): PREDICT query 1 / 2 under MEMBER_FAMILY_QUERY, a RESULT of two outputs.
comptime _ALS_QUERY_RECOMMEND = 1
comptime _ALS_QUERY_SIMILAR = 2
comptime _ALS_QUERY_SIMILAR_USERS = 3  # (the option words of similar_items, userid and filter_users in them)
#: their option words: recommend [0] userid (one id), [1] N, [2] filter_already_liked_items, [3] .. [5] user_items'
#: matrix header (given, rows, cols), [6] filter_items' count, [7] userid's form (1 one id, 2 an array of ids), [8]
#: the array's count; similar_items [0] itemid (one id), [1] N, [2] filter_items' count, [3] itemid's form, [4] the
#: array's count. The tails follow the option words in the keywords' order: the id array's float64 ids (when an
#: array), user_items' float32 values (when given), then filter_items' float64 ids (each count_tail value its
#: elements, or one address word when lent: core/member_lent.mojo).
comptime _ALS_OPTION_USER_ITEMS = 3
comptime _ALS_OPTION_FILTER = 6
comptime _ALS_OPTION_FORM = 7
comptime _ALS_OPTION_IDS = 8
comptime _ALS_OPTION_HEAD = 9
comptime _ALS_SIMILAR_FILTER = 2
comptime _ALS_SIMILAR_FORM = 3
comptime _ALS_SIMILAR_IDS = 4
comptime _ALS_SIMILAR_HEAD = 5
#: the id's form word of an array of ids (implicit's batch call: a rows x N answer)
comptime _ALS_FORM_ARRAY = 2.0


#: recalculate_user (4), recalculate_item (5) and explain (6), made of the fitted factors by recsys/als_estimator.mojo (its ALS_USER, ALS_ITEM,
#: ALS_WHY: the query less 3). Their option words: [0] the id, [1] .. [3] the matrix' header, then [4] the id's form and [5] its count, or of
#: explain [4] itemid and [5] N; the tails are the ids (of an array) and the matrix' values.
comptime _ALS_QUERY_AGAIN = 4
comptime _ALS_QUERY_LAST = 6
comptime _ALS_AGAIN_HEAD = 6


def _query_als_again(slot: _Slot, call: _Call) raises:
    """implicit's recalculate_user(userid, user_items), recalculate_item(itemid, item_users) and explain(userid, user_items, itemid, N=10), with the
    weights of this state's fit: the matrix has a row for each id, or one of every id up to it. The rows stand in `als_scores`, or explain's
    contributions and, behind them, their sum; its ids in `als_ids`. Once per call; a matrix whose rows are the ids' is read in place."""
    if not slot[].fitted:
        raise Error("RuntimeError: AlternatingLeastSquares is not fitted; call fit first")
    var form = call[].block - _ALS_QUERY_AGAIN + 1
    var items = form == 2
    var why = form == 3
    var method = String("explain") if why else (String("recalculate_item") if items else String("recalculate_user"))
    var id_name = String("itemid") if items else String("userid")
    var name = String("item_users") if items else String("user_items")
    if call[].param_count < _ALS_AGAIN_HEAD or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AlternatingLeastSquares query takes its keywords' option words")
    var o = _F64P(unsafe_from_address=call[].params)
    var cols = slot[].count if items else Int(slot[].scalars[1])
    var wide = slot[].features if items else Int(slot[].scalars[_ALS_ITEM_WIDTH])
    if cols < 1:
        raise Error("ValueError: " + method + ": this AlternatingLeastSquares holds item_factors only (it was loaded for similar_items); load "
            + "a fitted model with user_factors")
    var tail = _ALS_AGAIN_HEAD
    var ids = List[Int]()
    if not why and o[unsafe_offset=4] == _ALS_FORM_ARRAY:
        var ids_word = o[unsafe_offset=5]
        var n_ids = member_tail_count(ids_word)
        if tail + member_tail_slots(ids_word) > call[].param_count:
            raise Error("mojolearn: internal error (please report it): the " + id_name + " array's ids are missing after the option words")
        var at = _F64P(unsafe_from_address=member_tail_address(call[].params, ids_word, tail))
        for k in range(n_ids):  # small-loop(the caller's ids, once per query)
            var v = at[unsafe_offset=k]
            var id = Int(v) if v == v and v > -9.2e18 and v < 9.2e18 else -1
            if Float64(id) != v:
                raise Error("TypeError: " + method + ": " + id_name + " entries must be integer ids, got " + String(v))
            ids.append(id)
        tail += member_tail_slots(ids_word)
    else:
        ids.append(Int(o[unsafe_offset=0]))
    var k = len(ids)
    if o[unsafe_offset=1] == 0.0:
        raise Error("TypeError: " + method + ": " + name + " is required: the rows that the " + id_name + " names")
    var rows = Int(o[unsafe_offset=2])
    if Int(o[unsafe_offset=3]) != cols:
        raise Error("ValueError: " + method + ": " + name + " of shape (" + String(rows) + ", " + String(Int(o[unsafe_offset=3])) + ") does not span the "
            + String(cols) + (" users" if items else " items") + " of the fit")
    if tail + member_matrix_slots(o[unsafe_offset=1], rows * cols) > call[].param_count:
        raise Error("mojolearn: internal error (please report it): " + name + "'s values are missing after the option words")
    var lent = List[Float32]()
    var x = call[].params + 8 * tail
    if o[unsafe_offset=1] == MEMBER_LENT_GIVEN:
        lent = member_matrix_take_f32(call[].params, o[unsafe_offset=1], tail, rows * cols)
        x = Int(lent.unsafe_ptr())
    var picked = List[Float32]()
    if rows != k:  # (implicit's form is a row an id; of a whole matrix each id's own)
        picked = List[Float32](length=max(k * cols, 1), fill=Float32(0))
        for i in range(k):  # small-loop(the ids asked for, a row's copy each)
            if ids[i] < 0 or ids[i] >= rows:
                raise Error("ValueError: " + method + ": " + name + " has " + String(rows) + " rows, neither one for each " + id_name + " (" + String(k)
                    + ") nor one for " + String(ids[i]))
            unsafe_memcpy(dest=picked.unsafe_ptr().unsafe_offset(i * cols), src=_F32P(unsafe_from_address=x + 4 * ids[i] * cols), count=cols)
        x = Int(picked.unsafe_ptr())
    slot[].als_found = -1
    slot[].als_rows = -1
    var most = 0
    var item = 0
    if why:
        item = Int(o[unsafe_offset=4])
        als_id_check(method, String("itemid"), item, cols, String("items"))
        if o[unsafe_offset=5] < 1.0:
            raise Error("ValueError: explain: N must be at least 1, got " + String(Int(o[unsafe_offset=5])))
        most = min(Int(o[unsafe_offset=5]), cols)
    var held = most if why else k * wide
    slot[].als_ids = List[Int32](length=max(most, 1), fill=Int32(-1))
    slot[].als_scores = List[Float32](length=held + 1, fill=Float32(0))
    if k > 0:
        var scores = Int(slot[].als_scores.unsafe_ptr())
        seam_als_listed([x, scores, _address(slot, 0 if items else 1), scores, scores + 4 * held, Int(slot[].als_ids.unsafe_ptr())],
                        [MEMBER_F32, k, cols, wide, 0, most, 1 if slot[].words[10] != 0.0 else 0, -1, form, item], slot[].words[2],
                        slot[].words[9])
    _ = len(lent)  # read by the call above through their addresses
    _ = len(picked)
    slot[].als_found = most if why else wide
    if not why and o[unsafe_offset=4] == _ALS_FORM_ARRAY:
        slot[].als_rows = k


def _query_als_result(slot: _Slot, call: _Call) raises:
    """`recommend(userid, user_items, N=10, filter_already_liked_items=True)` / `similar_items(itemid, N=10)` on the
    C library and the Mojo API (lane AUDIT-P3-M-XDEC; were c_pending): the Python door's `als_public_query` in its
    order (bindings/member_xdecomp_boundary_door.mojo:6068-6140: the fitted check, the id's row check against the
    held rows BEFORE N, N's refusal with its value, user_items only with the filter and a given array), then THE SAME
    query body (`_query_als`: the same kit runs, `als_recommend_run` / `als_similar_run`) into the state's own result
    lists, sized min(N, n_items) as the door's two stores, exported by name right after the call (the RESULT's
    `ids` int32 and `scores` float32). The id and N come from the method's option words (int() of the caller's
    values, the door's `kit_int`); user_items is read in place (no copy). Once per call; the top-N lists are this
    state's (one allocation each per call, as the door allocates its two stores per call)."""
    if not slot[].fitted:
        raise Error("RuntimeError: AlternatingLeastSquares is not fitted; call fit first")
    var of_users = call[].block == _ALS_QUERY_SIMILAR_USERS
    var similar = call[].block == _ALS_QUERY_SIMILAR or of_users
    if not similar and call[].block != _ALS_QUERY_RECOMMEND:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AlternatingLeastSquares member has no query " + String(call[].block))
    var needed = _ALS_SIMILAR_HEAD if similar else _ALS_OPTION_HEAD
    if call[].param_count < needed or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AlternatingLeastSquares query takes its keywords' option words")
    var o = _F64P(unsafe_from_address=call[].params)
    var index = Int(o[unsafe_offset=0])
    var count = Int(o[unsafe_offset=1])
    var by_items = similar and not of_users
    var item_rows = Int(slot[].scalars[0 if of_users else 1])  # (the rows an answer is chosen from)
    var id_rows = item_rows if similar else Int(slot[].scalars[0])
    var method = String("similar_items") if by_items else (String("similar_users") if of_users else String("recommend"))
    var id_name = String("itemid") if by_items else String("userid")
    var id_what = String("items") if by_items else String("users")
    if not by_items and id_rows < 1:
        raise Error("ValueError: " + method + ": this AlternatingLeastSquares holds item_factors only (it was "
            + "loaded for similar_items); load a fitted model with user_factors to " + ("find similar users" if of_users else "recommend"))
    # implicit's batch form: an ARRAY of ids (its form word 2) answers rows x N, one row per id; one id the 1-D
    # answer. The array's ids are the first tail (the keywords' order); each is checked as one id is.
    var batch = o[unsafe_offset=_ALS_SIMILAR_FORM if similar else _ALS_OPTION_FORM] == _ALS_FORM_ARRAY
    var tail = needed
    var batch_ids = List[Int]()
    if batch:
        var ids_word = o[unsafe_offset=_ALS_SIMILAR_IDS if similar else _ALS_OPTION_IDS]
        var n_ids = member_tail_count(ids_word)
        if tail + member_tail_slots(ids_word) > call[].param_count:
            raise Error("mojolearn: internal error (please report it): the " + id_name + " array's ids are missing after the option words")
        var at = _F64P(unsafe_from_address=member_tail_address(call[].params, ids_word, tail))
        batch_ids.reserve(n_ids)
        for k in range(n_ids):  # the caller's ids, once per query (admission, as one id's check)
            var v = at[unsafe_offset=k]
            var id = Int(v) if v == v and v > -9.2e18 and v < 9.2e18 else -1
            if Float64(id) != v:
                raise Error("TypeError: " + method + ": " + id_name + " entries must be integer ids, got "
                    + String(v))
            als_id_check(method, id_name, id, id_rows, id_what)
            batch_ids.append(id)
        tail += member_tail_slots(ids_word)
    else:
        # the id's row check, before N (the door's order; the member's own check never fires after it)
        als_id_check(method, id_name, index, id_rows, id_what)
    if als_count_refused(count):
        raise Error(method + ": N must be non-negative, got " + String(count))
    var words = List[Float64](length=XDECOMP_ALS_QUERY_WORDS, fill=0.0)
    words[0] = 2.0 if of_users else (1.0 if similar else 0.0)
    words[1] = Float64(index)
    words[2] = Float64(count)
    var user_items = MemberMatrix()
    var lent_user_items = List[Float32]()
    if not similar and o[unsafe_offset=_ALS_OPTION_USER_ITEMS] != 0.0:
        # user_items given: its values are the next tail, read when `filter_already_liked_items` is truthy (the
        # door's `Bool(args[3]) and args[1] is not None`): the packed float32 matrix, read in place as the door's
        # admitted array is; a lent one converted once (core/member_lent.mojo `member_matrix_take_f32`)
        var rows = Int(o[unsafe_offset=_ALS_OPTION_USER_ITEMS + 1])
        var cols = Int(o[unsafe_offset=_ALS_OPTION_USER_ITEMS + 2])
        var slots = member_matrix_slots(o[unsafe_offset=_ALS_OPTION_USER_ITEMS], rows * cols)
        if tail + slots > call[].param_count:
            raise Error("mojolearn: internal error (please report it): a recommend's option words hold user_items after their nine option words")
        if o[unsafe_offset=2] != 0.0:
            if o[unsafe_offset=_ALS_OPTION_USER_ITEMS] == MEMBER_LENT_GIVEN:
                lent_user_items = member_matrix_take_f32(call[].params, o[unsafe_offset=_ALS_OPTION_USER_ITEMS], tail, rows * cols)
                user_items = MemberMatrix(Int(lent_user_items.unsafe_ptr()), rows, cols)
            else:
                user_items = MemberMatrix(call[].params + 8 * tail, rows, cols)
            words[3] = 1.0
        tail += slots
    # implicit's filter_items: the ids left out of the answer, as a skip row over the fitted items (x_decomp/
    # als_run.mojo `als_filter_row`); its address in query word 4 (0: none)
    var filter_word = o[unsafe_offset=_ALS_SIMILAR_FILTER if similar else _ALS_OPTION_FILTER]
    var filter_count = member_tail_count(filter_word)
    var filter_row = List[Float32]()
    if filter_count > 0:
        if tail + member_tail_slots(filter_word) > call[].param_count:
            raise Error("mojolearn: internal error (please report it): filter_items' ids are missing after the option words")
        filter_row = als_filter_row(member_tail_address(call[].params, filter_word, tail), filter_count, item_rows, method,
                                    String("filter_users") if of_users else String("filter_items"),
                                    String("users") if of_users else String("items"))
        words[4] = Float64(Int(filter_row.unsafe_ptr()))
    var bound = min(count, item_rows)  # the door's bound of its two stores
    slot[].als_found = -1
    slot[].als_rows = -1
    if batch:
        # implicit's batch answer: rows x min(N, items), row i for id i, written once into the state's lists
        var k = len(batch_ids)
        slot[].als_ids = List[Int32](length=max(k * bound, 1), fill=Int32(0))
        slot[].als_scores = List[Float32](length=max(k * bound, 1), fill=Float32(0))
        if k * bound > 0:
            _query_als_rows(slot, call, similar, of_users, batch_ids, bound, user_items, Int(filter_row.unsafe_ptr())
                            if filter_count > 0 else 0)
        slot[].als_found = bound
        slot[].als_rows = k
        _ = len(filter_row)  # read by the batch body through its address
        _ = len(lent_user_items)  # read by the batch body through user_items
        return
    slot[].als_ids = List[Int32](length=max(bound, 1), fill=Int32(0))
    slot[].als_scores = List[Float32](length=max(bound, 1), fill=Float32(0))
    var table: List[Int] = [Int(slot[].als_ids.unsafe_ptr()), Int(slot[].als_scores.unsafe_ptr()), bound]
    # the query body reads the door's call form: its four words, the table of the two stores in dst, user_items in y
    var given_params = call[].params
    var given_count = call[].param_count
    var given_dst = call[].dst
    var given_y = call[].y
    call[].params = Int(words.unsafe_ptr())
    call[].param_count = XDECOMP_ALS_QUERY_WORDS
    call[].dst = MemberMatrix(Int(table.unsafe_ptr()), 1, 3, MEMBER_I64)
    call[].y = user_items
    try:
        _query_als(slot, call)
    finally:
        call[].params = given_params
        call[].param_count = given_count
        call[].dst = given_dst
        call[].y = given_y
    slot[].als_found = call[].out_cols
    _ = len(words)  # read by the query body through call.params: named again past it
    _ = len(table)  # read by the query body through call.dst
    _ = len(filter_row)  # read by the query body through query word 4
    _ = len(lent_user_items)  # read by the query body through call.y


def _export_als_result(slot: _Slot, call: _Call) raises:
    """The RESULT's outputs of the last `_query_als_result` (by name): `ids` int32 and `scores` float32, 1 x c and
    rank 1 for one id; rows x c and rank 2 for an array of ids (implicit's batch answer). The rank rides the view's
    `steps` word (the schema's "rank": "call", core/member_result.mojo: -1 rank 1, 0 rank 2)."""
    if slot[].als_found < 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this AlternatingLeastSquares state holds no recommend / similar_items result")
    var c = slot[].als_found
    var rows = slot[].als_rows if slot[].als_rows >= 0 else 1
    if call[].block == XDECOMP_BLOCK_ALS_SUM:  # (explain's alone: behind its contributions)
        call[].dst = MemberMatrix(Int(slot[].als_scores.unsafe_ptr()) + 4 * c, 1, 1, MEMBER_F32)
    elif call[].block == XDECOMP_BLOCK_ALS_IDS:
        call[].dst = MemberMatrix(Int(slot[].als_ids.unsafe_ptr()), rows, c, MEMBER_I32)
    else:
        call[].dst = MemberMatrix(Int(slot[].als_scores.unsafe_ptr()), rows, c, MEMBER_F32)
    call[].dst.steps = 0 if slot[].als_rows >= 0 else -1


def _export_als(slot: _Slot, call: _Call) raises:
    var block = call[].block
    var by_index = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0
    # THE BLOCKS THIS STATE HOLDS (lane cfix-e): scalars, user_factors (none in a state imported for
    # similar_items: n_users 0), item_factors. The count was 3 for every state, so a save or the fitted digest of a
    # state with no user block asked for it and was refused.
    var users = slot[].count >= 1
    var held = 3 if users else 2
    if by_index:
        if block < 0 or block >= held:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AlternatingLeastSquares member has no fitted block index " + String(block))
        if block == 0:
            block = MEMBER_BLOCK_SCALARS
        elif users:
            block = XDECOMP_BLOCK_COMPONENTS + block - 1
        else:
            block = XDECOMP_BLOCK_COMPONENTS + 1  # index 1 without a user block: item_factors
    if block == MEMBER_BLOCK_SCALARS and by_index:
        call[].dst = _saved_scalars(slot, 4)  # word 4: the sweep loop's nanoseconds
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == XDECOMP_BLOCK_COMPONENTS:
        if slot[].count < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this AlternatingLeastSquares state holds no user_factors block")
        call[].dst = MemberMatrix(_address(slot, 0), slot[].count, slot[].features)
    elif block == XDECOMP_BLOCK_COMPONENTS + 1:
        call[].dst = MemberMatrix(_address(slot, 1), Int(slot[].scalars[1]), Int(slot[].scalars[_ALS_ITEM_WIDTH]))
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AlternatingLeastSquares member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = held


def _import_als(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in (scalars: at least the six head words; then user_factors when held, item_factors);
    MEMBER_IMPORT_DONE completes the state. A state with n_users 0 holds item_factors only (similar_items)."""
    var estimator = String("AlternatingLeastSquares")
    if slot[].fitted or len(slot[].blocks) != 2:
        slot[].clear()
        slot[].blocks.append(List[Float32]())
        slot[].blocks.append(List[Float32]())
    var block = call[].block
    if block == MEMBER_BLOCK_SCALARS:
        var size = call[].x.rows * call[].x.cols
        if not call[].x.dense_host(MEMBER_F64) or size < _ALS_HEAD:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is at least six host float64 words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=size, fill=0.0)
        for index in range(size):  # driver-loop: the fitted scalars
            slot[].scalars[index] = source[unsafe_offset=index]
    elif block == XDECOMP_BLOCK_COMPONENTS or block == XDECOMP_BLOCK_COMPONENTS + 1:
        var size = call[].x.rows * call[].x.cols
        var words = List[Float32](length=size, fill=0.0)
        if size > 0:
            _dense(call[].x, "a fitted block", estimator)
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=size)
        slot[].blocks[block - XDECOMP_BLOCK_COMPONENTS] = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) < _ALS_HEAD:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its scalars block")
    var users = Int(slot[].scalars[0])
    var items = Int(slot[].scalars[1])
    var f = Int(slot[].scalars[2])
    var fi = Int(slot[].scalars[_ALS_ITEM_WIDTH])
    var users_ok = (users == 0 and f == 0 and len(slot[].blocks[0]) == 0) or (
        users >= 1 and f >= 1 and len(slot[].blocks[0]) == users * f)
    if not users_ok or items < 1 or fi < 1 or len(slot[].blocks[1]) != items * fi:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs item_factors (and user_factors when held), "
            + "of their sizes")
    slot[].count = users
    slot[].features = f
    slot[].fitted = True


def _export_fit_loop(slot: _Slot, call: _Call) raises:
    """`fit_loop_` (XDECOMP_BLOCK_FIT_LOOP, by name; lane P3-M-XDEC): the float64 (iterations, milliseconds) pair
    of the state's last member fit, from its scalars' iteration and nanosecond words, as the Python door packs it at
    fit (core/fit_loop_clock.mojo `FitLoop.milliseconds`: the same division). A state that holds no loop record (an
    import) refuses in Python's words for a loaded model, which has no `fit_loop_`. Once per attribute read: two
    words written into the slot's own pair, nothing on a fit or a query."""
    var kind = slot[].kind()
    var at_iterations = 2
    var at_ns = -1
    if kind == XDECOMP_KIND_NMF:
        at_ns = 4
    elif kind == XDECOMP_KIND_ICA:
        at_ns = 5
    elif kind == XDECOMP_KIND_FA:
        at_ns = 3
    elif kind == XDECOMP_KIND_ALS:
        at_iterations = 3
        at_ns = 4
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block " + String(call[].block))
    if not slot[].looped or len(slot[].scalars) <= at_ns:
        raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'fit_loop_'")
    var loop = FitLoop(Int(slot[].scalars[at_iterations]), Int(slot[].scalars[at_ns]), True)
    var pair: List[Float64] = [Float64(loop.iterations), loop.milliseconds()]
    slot[].loop_ms = pair^
    call[].dst = MemberMatrix(Int(slot[].loop_ms.unsafe_ptr()), 1, 2, MEMBER_F64)
    call[].block = XDECOMP_BLOCK_FIT_LOOP


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    if call[].block == MEMBER_BLOCK_NOTICES and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        _export_notices(slot, call)
        return
    if not slot[].fitted:
        _not_fitted(_name(slot))
    if call[].block == XDECOMP_BLOCK_FIT_LOOP and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        _export_fit_loop(slot, call)  # `fit_loop_` by name (one compare on every other export)
        return
    if (call[].block == XDECOMP_BLOCK_ALS_LOSS and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0
            and slot[].kind() == XDECOMP_KIND_ALS):
        # `training_loss_` by name (lane P3-M-XDEC): the recorded losses after the head, as the door lists them
        # (bindings/member_xdecomp_boundary_door.mojo:5895-5900: only with calculate_training_loss, NEW word [8])
        if slot[].words[8] == 0.0 or len(slot[].scalars) < _ALS_HEAD:
            raise Error("AttributeError: 'AlternatingLeastSquares' object has no attribute 'training_loss_'")
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + 8 * _ALS_HEAD, 1,
                                  len(slot[].scalars) - _ALS_HEAD, MEMBER_F64)
        call[].block = XDECOMP_BLOCK_ALS_LOSS
        return
    if ((call[].block == XDECOMP_BLOCK_ALS_IDS or call[].block == XDECOMP_BLOCK_ALS_SCORES or call[].block == XDECOMP_BLOCK_ALS_SUM)
            and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0 and slot[].kind() == XDECOMP_KIND_ALS):
        _export_als_result(slot, call)  # recommend / similar_items' RESULT (lane AUDIT-P3-M-XDEC)
        return
    if (call[].block == XDECOMP_BLOCK_EXECUTION and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0
            and (slot[].kind() == XDECOMP_KIND_ISOMAP or slot[].kind() == XDECOMP_KIND_LLE)):
        if slot[].tree.report[NEIGHBOR_EXEC_COLUMN] == Int32(0):
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'execution_'")
        call[].dst = MemberMatrix(Int(slot[].tree.report.unsafe_ptr()), 1, NEIGHBOR_EXEC_KEPT, MEMBER_I32)
        call[].block = XDECOMP_BLOCK_EXECUTION
        return
    if slot[].kind() == XDECOMP_KIND_NMF:
        _export_nmf(slot, call)
        return
    if _is_rp(slot[].kind()):
        _export_rp(slot, call)
        return
    if slot[].kind() == XDECOMP_KIND_ICA:
        _export_ica(slot, call)
        return
    if slot[].kind() == XDECOMP_KIND_FA:
        _export_fa(slot, call)
        return
    if _is_kit(slot[].kind()):
        _export_kit(slot, call)
        return
    if slot[].kind() == XDECOMP_KIND_ENVELOPE:
        _export_mcd(slot, call)
        return
    if slot[].kind() == XDECOMP_KIND_LDA:
        _export_lda(slot, call)
        return
    if _is_mani(slot[].kind()):
        _export_mani(slot, call)
        return
    if slot[].kind() == XDECOMP_KIND_ALS:
        _export_als(slot, call)
        return
    if slot[].kind() == XDECOMP_KIND_MBNMF:
        _export_nmf_batch(slot, call)
        return
    if slot[].kind() == XDECOMP_KIND_RBM:
        _export_rbm(slot, call)
        return
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        block = _block_index(block)
    var count = slot[].count
    var features = slot[].features
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == XDECOMP_BLOCK_COMPONENTS:
        call[].dst = MemberMatrix(_address(slot, 0), count, features)
    elif block >= XDECOMP_BLOCK_SINGULAR and block <= XDECOMP_BLOCK_RATIO:
        var k = block - XDECOMP_BLOCK_COMPONENTS
        var width = features if (block == XDECOMP_BLOCK_MEAN or block == XDECOMP_BLOCK_VAR) else count
        call[].dst = MemberMatrix(_address(slot, k), 1, width)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IncrementalPCA member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 7


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    var block = call[].block
    _release(slot)
    if _assigned(slot, call):
        return  # a fitted attribute assigned (MEMBER_IMPORT_SET): the state stays fitted (lane w14-core item 2)
    if slot[].kind() == XDECOMP_KIND_NMF:
        _import_nmf(slot, call)
        return
    if _is_rp(slot[].kind()):
        _import_rp(slot, call)
        return
    if slot[].kind() == XDECOMP_KIND_ICA:
        _import_ica(slot, call)
        return
    if slot[].kind() == XDECOMP_KIND_FA:
        _import_fa(slot, call)
        return
    if _is_kit(slot[].kind()):
        _import_kit(slot, call)
        return
    if slot[].kind() == XDECOMP_KIND_ENVELOPE:
        _import_mcd(slot, call)
        return
    if slot[].kind() == XDECOMP_KIND_LDA:
        _import_lda(slot, call)
        return
    if _is_mani(slot[].kind()):
        _import_mani(slot, call)
        return
    if slot[].kind() == XDECOMP_KIND_ALS:
        _import_als(slot, call)
        return
    if slot[].kind() == XDECOMP_KIND_MBNMF:
        _import_nmf_batch(slot, call)
        return
    if slot[].kind() == XDECOMP_KIND_RBM:
        _import_rbm(slot, call)
        return
    if slot[].fitted or len(slot[].blocks) != 6:
        slot[].clear()
        for _ in range(6):  # driver-loop: six fitted blocks
            slot[].blocks.append(List[Float32]())
    if block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != _IPCA_SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is five host float64 words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=_IPCA_SCALARS, fill=0.0)
        for index in range(_IPCA_SCALARS):  # driver-loop: five fitted scalars
            slot[].scalars[index] = source[unsafe_offset=index]
    elif block >= XDECOMP_BLOCK_COMPONENTS and block <= XDECOMP_BLOCK_RATIO:
        var size = call[].x.rows * call[].x.cols
        var words = List[Float32](length=size, fill=0.0)
        if size > 0:
            _dense(call[].x, "a fitted block", estimator)
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=size)
        slot[].blocks[block - XDECOMP_BLOCK_COMPONENTS] = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _IPCA_SCALARS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its scalars block")
    var count = Int(slot[].scalars[0])
    var features = Int(slot[].scalars[1])
    if (count < 1 or features < 1 or len(slot[].blocks[0]) != count * features or len(slot[].blocks[1]) != count
            or len(slot[].blocks[2]) != features or len(slot[].blocks[3]) != features
            or len(slot[].blocks[4]) != count or len(slot[].blocks[5]) != count):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs every fitted block, of the fitted sizes")
    slot[].count = count
    slot[].features = features
    slot[].fitted = True


def _ica_width(requested: Float64, whiten: Float64, features: Int) raises -> Int:
    """FastICA's transform width before a fit: min(n_components, n_features)
    when whitening with an integer n_components (a fit on fewer rows than
    that is narrower: the fit refuses the buffer then); otherwise the width
    is min(rows, n_features), chosen by the fit."""
    if whiten != 0.0 and requested >= 0.0 and features > 0:
        return min(Int(requested), features)
    # "known after its fit": a fit output's sizing then presents the width after the fit (core/member_present_entry.mojo
    # `_WIDTH_AFTER_FIT`)
    raise Error("NotFittedError: a FastICA member with this n_components or whiten has its output width known after "
        + "its fit")


def _fa_width(asked: Int, requested: Float64, features: Int, fitted: Int) raises -> Int:
    """FactorAnalysis: transform n_components_ (n_features when n_components
    is falsy), score_samples one value per row; no inverse."""
    if asked == MEMBER_OP_SCORE_SAMPLES:
        return 1
    if asked != MEMBER_OP_TRANSFORM:
        member_unsupported("FactorAnalysis", asked)
    if fitted >= 0:
        return fitted
    return Int(requested) if requested >= 0.5 else features


def _rbm_outputs(asked: Int, components: Int) raises -> Int:
    """BernoulliRBM: transform n_components, score_samples one value a row; no inverse."""
    if asked == MEMBER_OP_SCORE_SAMPLES:
        return 1
    if asked != MEMBER_OP_TRANSFORM:
        member_unsupported("BernoulliRBM", asked)
    return components


def _query_outputs(slot: _Slot, call: _Call) raises:
    """The size of a fitted state's schema QUERY (lane fix-classical), as the query itself writes it:
    MinCovDet / EllipticEnvelope (kind 14) get_precision (TRANSFORM query 1, `_derived_mcd`: p x p) and mahalanobis
    (SCORE_SAMPLES query `_MCD_QUERY_MAHALANOBIS`, `_query_mcd`: one value per X row); FactorAnalysis get_covariance /
    get_precision (TRANSFORM queries 1 / 2, `_derived_fa`: d x d). Every other query is refused in member-ABI words
    (the core's "not sized" refusal: its dsts are passed). `call.dst.rows` the rows, `out_cols`, float32. Once per
    sizing call; nothing on the queries themselves."""
    var op = call[].flags & ~(MEMBER_FAMILY_QUERY | MEMBER_FIT_OPTIONS)
    var kind = slot[].kind()
    call[].classes = 0
    call[].out_dtype = MEMBER_F32
    # lane w696: IncrementalPCA get_covariance / get_precision (TRANSFORM queries 1 / 2, `_derived_ipca`: d x d, lane
    # w530-t16) are sized here too; they were refused "not sized by the core" (no X gives d)
    var square = (kind == XDECOMP_KIND_ENVELOPE and op == MEMBER_OP_TRANSFORM
                  and (call[].block == 1 or call[].block == _MCD_QUERY_CORRECT)) or (
        (kind == XDECOMP_KIND_FA or kind == XDECOMP_KIND_IPCA) and op == MEMBER_OP_TRANSFORM
        and (call[].block == 1 or call[].block == 2))
    var per_row = kind == XDECOMP_KIND_ENVELOPE and op == MEMBER_OP_SCORE_SAMPLES and (
        call[].block == _MCD_QUERY_MAHALANOBIS)
    if not square and not per_row:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an XDecomp member sizes no query " + String(call[].block) + " of operation "
            + String(op))
    if not slot[].fitted:
        _not_fitted(_name(slot))
    if square:
        call[].dst.rows = slot[].features
        call[].out_cols = slot[].features
        return
    call[].dst.rows = call[].x.rows
    call[].out_cols = 1


def _outputs(call: _Call) raises:
    """`call.out_cols` of transform / inverse_transform. Before a fit the
    transform width is known only for an integer n_components."""
    call[].classes = 0
    # Every transform / inverse_transform of the family writes float32.
    call[].out_dtype = MEMBER_F32
    if call[].state == 0:
        # Asked before any state (`member_outputs`): from the parameter words.
        if call[].param_count < 2 or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an XDecomp member's output width needs its parameter words")
        var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        var kind = Int(words[unsafe_offset=0])
        var asked_first = call[].flags
        if kind == XDECOMP_KIND_RBM:
            call[].out_cols = _rbm_outputs(asked_first, Int(words[unsafe_offset=1]))
            return
        if kind == XDECOMP_KIND_FA:
            call[].out_cols = _fa_width(asked_first, words[unsafe_offset=1], call[].x.cols, -1)
            return
        if _is_kit(kind):
            call[].out_cols = _kit_width(words, asked_first, call[].x.cols, -1)
            return
        if kind == XDECOMP_KIND_ENVELOPE:
            call[].out_cols = _mcd_width(asked_first, call[].out_dtype)
            return
        if kind == XDECOMP_KIND_LDA:
            if asked_first != MEMBER_OP_TRANSFORM:
                member_unsupported("LatentDirichletAllocation", asked_first)
            call[].out_cols = Int(words[unsafe_offset=1])
            return
        if kind == XDECOMP_KIND_ALS:
            member_unsupported(_kind_name(kind), asked_first)
        if _is_mani(kind):
            # MDS / ClassicalMDS (lane cfix-e): no transform, but fit_transform (a FIT with fit_output TRANSFORM)
            # writes the embedding, so TRANSFORM's width is asked for it, as of Isomap and LLE
            if asked_first != MEMBER_OP_TRANSFORM:
                member_unsupported(_kind_name(kind), asked_first)
            call[].out_cols = Int(words[unsafe_offset=8]) if _mani_components_word8(kind) else Int(words[unsafe_offset=6])
            return
        if asked_first == MEMBER_OP_INVERSE_TRANSFORM:
            call[].out_cols = call[].x.cols
            return
        if asked_first != MEMBER_OP_TRANSFORM:
            member_unsupported(_kind_name(kind), asked_first)
        if kind == XDECOMP_KIND_ICA:
            call[].out_cols = _ica_width(words[unsafe_offset=1], words[unsafe_offset=2], call[].x.cols)
            return
        if _is_nmf(kind) and words[unsafe_offset=2] == Float64(NMF_INIT_GIVEN):
            # init='custom' (lane P3-M-XDEC): the width is H's rows, a fit keyword; n_components is not read
            raise Error("NotFittedError: an " + _kind_name(kind) + " member with init='custom' knows its output width "
                        + "(the rows of H) at its fit")
        if words[unsafe_offset=1] >= 0.0:
            call[].out_cols = Int(words[unsafe_offset=1])
            return
        if _is_nmf(kind):
            call[].out_cols = call[].x.cols
            return
        raise Error("NotFittedError: a " + _kind_name(kind) + " member with this n_components knows its output width "
                    + "after its fit")
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        # lane fix-classical (smoke 2afcec3334: "MinCovDet.get_precision's output is not sized by the core", 5 verify
        # lanes): a schema query asked AS ITSELF by the core's sizing (core/member_host_door.mojo
        # `member_host_call_result`: MEMBER_FAMILY_QUERY, `block` the query, sized only when the member answers rows).
        # One bit test for every other OUTPUTS ask
        _query_outputs(slot, call)
        return
    var asked = call[].flags
    if slot[].kind() == XDECOMP_KIND_RBM:
        call[].out_cols = _rbm_outputs(asked, slot[].count if slot[].fitted else Int(slot[].words[1]))
        return
    if slot[].kind() == XDECOMP_KIND_FA:
        call[].out_cols = _fa_width(asked, slot[].words[1], call[].x.cols, slot[].count if slot[].fitted else -1)
        return
    if slot[].kind() == XDECOMP_KIND_ENVELOPE:
        call[].out_cols = _mcd_width(asked, call[].out_dtype)
        return
    if slot[].kind() == XDECOMP_KIND_LDA:
        if asked != MEMBER_OP_TRANSFORM:
            member_unsupported(_name(slot), asked)
        call[].out_cols = slot[].count if slot[].fitted else Int(slot[].words[1])
        return
    if slot[].kind() == XDECOMP_KIND_ALS:
        member_unsupported(_name(slot), asked)
    if _is_mani(slot[].kind()):
        # MDS / ClassicalMDS: fit_transform's embedding width (no transform; the call itself refuses one)
        if asked != MEMBER_OP_TRANSFORM:
            member_unsupported(_name(slot), asked)
        if slot[].fitted:
            call[].out_cols = slot[].count
        else:
            call[].out_cols = Int(slot[].words[8]) if _mani_components_word8(slot[].kind()) else Int(slot[].words[6])
        return
    if _is_kit(slot[].kind()):
        var held_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
        call[].out_cols = _kit_width(held_words, asked, slot[].features if slot[].fitted else call[].x.cols,
                                     slot[].count if slot[].fitted else -1)
        return
    if asked != MEMBER_OP_TRANSFORM and asked != MEMBER_OP_INVERSE_TRANSFORM:
        member_unsupported(_name(slot), asked)
    if slot[].fitted:
        call[].out_cols = slot[].count if asked == MEMBER_OP_TRANSFORM else slot[].features
        return
    if asked == MEMBER_OP_INVERSE_TRANSFORM and _is_nmf(slot[].kind()):
        raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet (its output width is known after its fit)")
    if asked == MEMBER_OP_TRANSFORM and slot[].kind() == XDECOMP_KIND_ICA:
        call[].out_cols = _ica_width(slot[].words[1], slot[].words[2], call[].x.cols)
        return
    if asked == MEMBER_OP_TRANSFORM and _is_nmf(slot[].kind()) and slot[].words[2] == Float64(NMF_INIT_GIVEN):
        # init='custom' (lane P3-M-XDEC): H's rows, known at the fit (n_components is not read)
        raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet (with init='custom' its output "
                    + "width is the rows of H, given at the fit)")
    if asked == MEMBER_OP_TRANSFORM and slot[].words[1] >= 0.0:
        call[].out_cols = Int(slot[].words[1])
        return
    raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet (its output width is known after its fit)")


def _capabilities(call: _Call) raises -> Int:
    """MEMBER_OP_CAPABILITIES before THE RESIDENT ROUTE's bits (`_xdecomp_member` adds them)."""
    var mask = MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
    if call[].state == 0:
        # The family's union.
        return (mask | MEMBER_CAN_INVERSE_TRANSFORM | MEMBER_CAN_SCORE | MEMBER_CAN_SCORE_SAMPLES
                | MEMBER_CAN_PREDICT | MEMBER_CAN_DECISION | MEMBER_CAN_NOTICES)
    # Kind-exact (`member_kind_capabilities`): an NMF state answers inverse
    # only when its route's image exports it (NMF_CAP_INVERSE at admit).
    # A random projection answers inverse always (2026-12-06; see its arm below).
    var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    var kind = held[].kind()
    if kind == XDECOMP_KIND_FA:
        return mask | MEMBER_CAN_SCORE | MEMBER_CAN_SCORE_SAMPLES
    if kind == XDECOMP_KIND_RBM:
        return mask | MEMBER_CAN_SCORE_SAMPLES
    if kind == XDECOMP_KIND_LDA:
        return mask | MEMBER_CAN_SCORE
    if kind == XDECOMP_KIND_MDS or kind == XDECOMP_KIND_CMDS:
        # Lane mf-member8: fit, export and import (a fitted MDS held by a
        # meta-estimator's state); no transform. ClassicalMDS likewise (wave 5). fit_transform is the fit's embedding_
        return MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_IGNORES_Y | MEMBER_FIT_OUTPUT_HELD
    if kind == XDECOMP_KIND_ALS:
        # fit, the two queries (PREDICT with the call's words), export and import (audit lane A5, wave 5)
        return MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_IGNORES_Y
    if _is_mani(kind):
        # transform of new rows only (no inverse, no score); no
        # MEMBER_CAN_TEST_ROWS (see the Isomap / LLE section). fit_transform is the fit's embedding_, which a transform of
        # the training rows is not (each is placed among its neighbors): a composition fits its next step on it
        return mask | MEMBER_FIT_OUTPUT_HELD
    if kind == XDECOMP_KIND_DL:
        mask |= MEMBER_FIT_OUTPUT_HELD  # fit_transform is the fit's own code, coded by fit_algorithm, not by transform's
    if kind == XDECOMP_KIND_ENVELOPE:
        if held[].words[4] <= 0.0:
            # MinCovDet (lane w3f3-f; contamination word 0, -1 its raw estimate): fit, export and import only.
            # scikit-learn's MinCovDet has no predict, decision_function or score_samples, and its fit(X, y=None)
            # ignores y.
            return MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_IGNORES_Y | MEMBER_CAN_NOTICES
        return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_DECISION | MEMBER_CAN_SCORE_SAMPLES
                | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_NOTICES)
    if _is_rp(kind):
        # Every random projection state answers inverse (Andrew 2026-12-06): with the stored pseudo-inverse, or
        # with one made per call from components_ (`_query_rp_rows`, scikit-learn's behaviour). Before, only a state
        # with compute_inverse_components or an imported inverse_components_ did.
        mask |= MEMBER_CAN_INVERSE_TRANSFORM
    elif not _is_nmf(kind) or (call[].route.flags & XDECOMP_ROUTE_NMF_INVERSE) != 0:
        mask |= MEMBER_CAN_INVERSE_TRANSFORM
    if _is_nmf(kind):
        # audit w994a: a transform solves W for all its rows at once: one start from X's mean and one stop from sums over
        # the rows (x_decomp/nmf_owner.mojo, nmf_batch.mojo `_solve_w`), so a row's W changes with the rows beside it
        mask |= MEMBER_ROWS_TOGETHER
        # audit w736a: the fit's max_iter warning (`_export_notices`), and fit_transform(X, W=..., H=...) asked with no
        # dst, whose W the one fit holds (`_holds_fit_output`): it was refused, its width being the rows of H
        mask |= MEMBER_CAN_NOTICES | MEMBER_FIT_OUTPUT_HELD
    elif kind == XDECOMP_KIND_ICA:
        mask |= MEMBER_CAN_NOTICES  # lane w790: the small eigenvalues' warning (`_export_notices`), which nothing asked for
    return mask


def _rows_bits(call: _Call) raises -> Int:
    """MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE on the store route (THE RESIDENT ROUTE note), for the family's
    union (no state) and for a state of a kind that reads X through `_rows` / `_mani_x`."""
    if not seq_rows_route(call[].route):
        return 0
    if call[].state != 0:
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        var kind = held[].kind()
        if kind == XDECOMP_KIND_ALS:  # (lane w928) its fit alone reads through `_rows`; no row index
            return MEMBER_DEVICE_X_FIT if member_handoff_route(call[].route) else 0
        if not _rows_kind(kind):
            return 0
        if member_handoff_route(call[].route):
            # A HAND-OFF X (lanes w833, w925): every one of these kinds reads X through `_rows` / `_mani_x`, which take the
            # slot into a pool id: the fit of each, the transform (and inverse_transform) of each that has one, the score
            # of FactorAnalysis, LatentDirichletAllocation and MinCovDet, every query of EllipticEnvelope and
            # BernoulliRBM's score_samples. A partial_fit reads its batch as the fit does. No kind keeps a caller's fit X (no MEMBER_BORROWS_FIT)
            var bits = MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE | MEMBER_DEVICE_X_FIT
            if (kind == XDECOMP_KIND_IPCA or kind == XDECOMP_KIND_MBDL or kind == XDECOMP_KIND_MBNMF
                    or kind == XDECOMP_KIND_RBM or kind == XDECOMP_KIND_LDA):
                bits |= MEMBER_DEVICE_X_STEP  # (the kinds with a partial_fit)
            if (kind == XDECOMP_KIND_FA or kind == XDECOMP_KIND_LDA or kind == XDECOMP_KIND_ENVELOPE
                    or kind == XDECOMP_KIND_RBM):
                bits |= MEMBER_DEVICE_X_PREDICT
            if kind == XDECOMP_KIND_ENVELOPE and held[].words[4] > 0.0:
                # EllipticEnvelope's decisions, as a transform's below (`_kit_out`), and its labels (`_mcd_labels`)
                bits |= MEMBER_DEVICE_DST_PREDICT | MEMBER_DEVICE_DST_CODES
            if kind != XDECOMP_KIND_ENVELOPE and kind != XDECOMP_KIND_MDS and kind != XDECOMP_KIND_CMDS:
                # lane w1042: and each leaves its transform in a hand-off dst, where it downloaded it: the pool's one
                # download writes a slot (x_decomp/resident.mojo `dev_download_run`; NMF's W is solved on the device for
                # it, x_decomp/nmf_owner.mojo)
                bits |= MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM
                if _is_nmf(kind) or kind == XDECOMP_KIND_DL or _is_mani(kind):
                    # what the fit itself answers of its rows (W, the code, the embedding: MEMBER_FIT_OUTPUT_HELD), in a
                    # slot the fit makes
                    bits |= MEMBER_FIT_OUTPUT_SLOT
            elif kind != XDECOMP_KIND_ENVELOPE:
                # (lane w1144) MDS and ClassicalMDS have no transform: these are their fit's embedding (`_mani_out`), in a slot
                # the fit makes or in one its caller gives
                bits |= MEMBER_FIT_OUTPUT_SLOT | MEMBER_DEVICE_DST_TRANSFORM
            return bits
    return MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE


def _handed_enter(call: _Call, operation: Int) raises:
    """A HAND-OFF X of any operation (lane w925): its deferred finite test on the device, then the slot's address word,
    which `member_rows_open` takes into a pool id. The test is the one the C library's host admission makes of a host X
    (x_decomp/decomp_families_host_admit.mojo `xdecomp_host_admit`), in its words and before the state changes: scikit-
    learn's for most kinds; the kit's for the dictionary learners, SparseCoder, the sparse PCAs, the robust covariances
    and the manifold kinds, which test the X they put on the device themselves (x_decomp/mani_kit_run.mojo
    `from_snapshot`) and so test a hand-off X of any caller here. NMF and MiniBatchNMF, whose kernels test the X they are
    given, are told that it was tested. An Isomap whose metric takes missing values tests X where it reads it (`_iso_missing`).
    One store call and one status word per call that is tested."""
    var kind = -1
    var missing = False
    if call[].state != 0:
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        kind = held[].kind()
        missing = kind == XDECOMP_KIND_ISOMAP and _iso_missing(Int(held[].words[5]))
    if missing:
        call[].flags &= ~MEMBER_X_UNTESTED
    elif kind >= 0 and ((call[].flags & MEMBER_X_UNTESTED) != 0 or _is_mani(kind)):
        if not member_handoff_finite(call[].route, call[].x):
            if _is_kit(kind) or kind == XDECOMP_KIND_ENVELOPE or _is_mani(kind):
                var code = operation == MEMBER_OP_INVERSE_TRANSFORM and not _is_spca(kind)
                raise Error((String("code") if code else String("X")) + ": input must be finite; NaN/inf are unsupported")
            raise Error(admitted_finite_wording(_kind_name(kind), "X"))
        if _is_nmf(kind):
            call[].flags |= MEMBER_X_FINITE
        call[].flags &= ~MEMBER_X_UNTESTED
    _ = member_handoff_enter(call, String("XDECOMP"), True)


def _xdecomp_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_INVERSE
        # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): every kind's
        # process-wide state has its own lock: the store (lock word), the x_decomp pool, stages and store words
        # (x_decomp/pool_slot.mojo, device.mojo X_DECOMP_STAGE, resident.mojo GRP_STAGE, member_store.mojo), the
        # resident fits (core FittedResidentStore), the kept factorizations (heap owners of their call), the arena
        # cache and fold stores; API tables and contexts are published once and used under the device-work lock.
        var bits = _capabilities(call) | _rows_bits(call)
        return (bits | MEMBER_GIL_FREE) if bits != 0 else 0
    if operation == MEMBER_OP_NEW:
        if call[].param_count < 1 or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an XDecomp member takes its parameter words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if source[unsafe_offset=0] == Float64(XDECOMP_KIND_IPCA):
            if call[].param_count != XDECOMP_IPCA_PARAM_COUNT:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IncrementalPCA member takes four parameters")
        elif source[unsafe_offset=0] == Float64(XDECOMP_KIND_NMF):
            if call[].param_count != XDECOMP_NMF_PARAM_COUNT:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an NMF member takes thirteen parameters")
        elif source[unsafe_offset=0] == Float64(XDECOMP_KIND_GRP) or source[unsafe_offset=0] == Float64(XDECOMP_KIND_SRP):
            if call[].param_count != XDECOMP_RP_PARAM_COUNT:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a random projection member takes six parameters")
        elif source[unsafe_offset=0] == Float64(XDECOMP_KIND_ICA):
            # (lane parity-main G04) plus the schema form's w_init values (`_inline_start_slots`)
            if (call[].param_count < XDECOMP_ICA_PARAM_COUNT
                    or call[].param_count != XDECOMP_ICA_PARAM_COUNT + _inline_start_slots(source, 9, 1)):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FastICA member takes twelve parameters and its w_init")
        elif source[unsafe_offset=0] == Float64(XDECOMP_KIND_FA):
            if (call[].param_count < XDECOMP_FA_PARAM_COUNT
                    or call[].param_count != XDECOMP_FA_PARAM_COUNT + max(Int(source[unsafe_offset=5]), 0)):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FactorAnalysis member takes six parameters and its noise_variance_init")
        elif _is_kit(Int(source[unsafe_offset=0])) and source[unsafe_offset=0] == Float64(Int(source[unsafe_offset=0])):
            var kind = Int(source[unsafe_offset=0])
            var wanted = XDECOMP_DL_PARAM_COUNT
            if kind == XDECOMP_KIND_MBDL:
                wanted = XDECOMP_MBDL_PARAM_COUNT
            elif kind == XDECOMP_KIND_CODER:
                wanted = XDECOMP_CODER_PARAM_COUNT
            elif kind == XDECOMP_KIND_SPCA:
                wanted = XDECOMP_SPCA_PARAM_COUNT
            elif kind == XDECOMP_KIND_MBSPCA:
                wanted = XDECOMP_MBSPCA_PARAM_COUNT
            if call[].param_count >= wanted:
                # (lane parity-main G04) plus the schema form's given starts' values (`_inline_start_slots`):
                # code_init / dict_init, dict_init, V_init / U_init
                if kind == XDECOMP_KIND_DL:
                    wanted += _inline_start_slots(source, XDECOMP_DL_INIT_WORD, 2)
                elif kind == XDECOMP_KIND_MBDL:
                    wanted += _inline_start_slots(source, XDECOMP_MBDL_INIT_WORD, 1)
                elif kind == XDECOMP_KIND_SPCA:
                    wanted += _inline_start_slots(source, XDECOMP_SPCA_INIT_WORD, 2)
            if call[].param_count != wanted and not (kind == XDECOMP_KIND_CODER and call[].param_count > wanted
                    and _coder_inline(call[].param_count, source[unsafe_offset=8], source[unsafe_offset=9], source[unsafe_offset=10])):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _kind_name(kind) + " member takes " + String(wanted) + " parameters")
        elif source[unsafe_offset=0] == Float64(XDECOMP_KIND_LDA):
            if call[].param_count != XDECOMP_LDA_PARAM_COUNT:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LatentDirichletAllocation member takes sixteen parameters")
        elif source[unsafe_offset=0] == Float64(XDECOMP_KIND_ENVELOPE):
            if call[].param_count != XDECOMP_ENVELOPE_PARAM_COUNT:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an EllipticEnvelope member takes six parameters")
        elif source[unsafe_offset=0] == Float64(XDECOMP_KIND_ISOMAP):
            if (call[].param_count < XDECOMP_ISOMAP_PARAM_COUNT or not _mani_count_fits(source, call[].param_count,
                    XDECOMP_ISOMAP_PARAM_COUNT + member_words_byte_slots(Int(source[unsafe_offset=11])))):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an Isomap member takes thirteen parameters, its "
                            + "radius text and its metric's values")
        elif source[unsafe_offset=0] == Float64(XDECOMP_KIND_LLE):
            if call[].param_count != XDECOMP_LLE_PARAM_COUNT:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LocallyLinearEmbedding member takes seventeen parameters")
        elif source[unsafe_offset=0] == Float64(XDECOMP_KIND_MDS):
            if not _mani_count_fits(source, call[].param_count, XDECOMP_MDS_PARAM_COUNT):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MDS member takes fifteen parameters and its metric's values")
        elif source[unsafe_offset=0] == Float64(XDECOMP_KIND_CMDS):
            if not _mani_count_fits(source, call[].param_count, XDECOMP_CMDS_PARAM_COUNT):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ClassicalMDS member takes seven parameters and its metric's values")
        elif source[unsafe_offset=0] == Float64(XDECOMP_KIND_ALS):
            if call[].param_count != XDECOMP_ALS_PARAM_COUNT:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AlternatingLeastSquares member takes eleven parameters")
        elif source[unsafe_offset=0] == Float64(XDECOMP_KIND_MBNMF):
            if call[].param_count != XDECOMP_MBNMF_PARAM_COUNT:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a MiniBatchNMF member takes nineteen parameters")
        elif source[unsafe_offset=0] == Float64(XDECOMP_KIND_RBM):
            if call[].param_count != XDECOMP_RBM_PARAM_COUNT:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a BernoulliRBM member takes six parameters")
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown or unpublished XDecomp member kind")
        var words = List[Float64](length=call[].param_count, fill=0.0)
        for index in range(call[].param_count):  # driver-loop: the parameter words
            words[index] = source[unsafe_offset=index]
        call[].state = _mint(words^)
        return 0
    if operation == MEMBER_OP_FREE:
        _free(call[].state)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    if operation == MEMBER_OP_EXPORT and (call[].flags & XDECOMP_DEVICE_RELEASE) != 0:
        # a refit about to allocate: this held state's device copies go now, or when the last call still
        # running on it ends (THE REFIT RELEASE); a later query re-uploads
        _release_or_owe(_Slot(unsafe_from_address=_STORE.lookup(call[].state)))
        return 0
    # A call on the pool route of a kind a refit releases is counted in flight (one lock word more per call,
    # none on a host image or another kind) so that release never frees a buffer it reads.
    var pool_route = (call[].route.flags & XDECOMP_ROUTE_POOL) != 0
    var slot = _Slot(unsafe_from_address=_lookup_pinned(call[].state, pool_route))
    var pinned = pool_route and _refit_released(slot[].kind())
    try:
        _xdecomp_operate(operation, slot, call)
    finally:
        if pinned:
            _unpin(slot)
    return 0


def _xdecomp_operate(operation: Int, slot: _Slot, call: _Call) raises:
    """A state's operation (`_xdecomp_member` after its lookup)."""
    var kind = slot[].kind()
    if operation == MEMBER_OP_FIT:
        if kind == XDECOMP_KIND_NMF:
            _fit_nmf(slot, call)
        elif _is_rp(kind):
            _fit_rp(slot, call)
        elif kind == XDECOMP_KIND_ICA:
            _fit_ica(slot, call)
        elif kind == XDECOMP_KIND_FA:
            _fit_fa(slot, call)
        elif kind == XDECOMP_KIND_DL or kind == XDECOMP_KIND_MBDL:
            _fit_dl(slot, call)
        elif kind == XDECOMP_KIND_CODER:
            _fit_coder(slot, call)
        elif _is_spca(kind):
            _fit_spca(slot, call)
        elif kind == XDECOMP_KIND_ENVELOPE:
            _fit_mcd(slot, call)
        elif kind == XDECOMP_KIND_LDA:
            _fit_lda(slot, call)
        elif kind == XDECOMP_KIND_ISOMAP:
            _fit_iso(slot, call)
        elif kind == XDECOMP_KIND_LLE:
            _fit_lle(slot, call)
        elif kind == XDECOMP_KIND_MDS:
            _fit_mds(slot, call)
        elif kind == XDECOMP_KIND_CMDS:
            _fit_cmds(slot, call)
        elif kind == XDECOMP_KIND_ALS:
            _fit_als(slot, call)
        elif kind == XDECOMP_KIND_MBNMF:
            _fit_nmf_batch(slot, call, False)
        elif kind == XDECOMP_KIND_RBM:
            _fit_rbm(slot, call, False)
        else:
            _fit_ipca(slot, call)
    elif kind == XDECOMP_KIND_ALS and operation == MEMBER_OP_PREDICT:
        if (call[].flags & MEMBER_FAMILY_QUERY) != 0:
            if call[].block >= _ALS_QUERY_AGAIN and call[].block <= _ALS_QUERY_LAST:
                _query_als_again(slot, call)
            else:
                _query_als_result(slot, call)  # the schema's recommend / similar_items (lane AUDIT-P3-M-XDEC)
        else:
            _query_als(slot, call)  # the Python door's table form
    elif kind == XDECOMP_KIND_ALS and operation != MEMBER_OP_EXPORT and operation != MEMBER_OP_IMPORT:
        # recommend / similar_items are PREDICT; the class has no transform, score or partial_fit
        member_unsupported(_name(slot), operation)
    elif kind == XDECOMP_KIND_IPCA and operation == MEMBER_OP_PARTIAL_FIT:
        _partial_ipca(slot, call)
    elif kind == XDECOMP_KIND_MBDL and operation == MEMBER_OP_PARTIAL_FIT:
        _partial_mbdl(slot, call)  # lane w520-s3: scikit-learn's MiniBatchDictionaryLearning.partial_fit
    elif kind == XDECOMP_KIND_MBNMF and operation == MEMBER_OP_PARTIAL_FIT:
        _fit_nmf_batch(slot, call, True)
    elif kind == XDECOMP_KIND_RBM and operation == MEMBER_OP_PARTIAL_FIT:
        _fit_rbm(slot, call, True)
    elif kind == XDECOMP_KIND_RBM and (operation == MEMBER_OP_TRANSFORM or operation == MEMBER_OP_SCORE_SAMPLES
            or operation == MEMBER_OP_PREDICT):
        _query_rbm(slot, call, operation)
    elif kind == XDECOMP_KIND_RBM and operation == MEMBER_OP_INVERSE_TRANSFORM:
        member_unsupported(_name(slot), operation)
    elif kind == XDECOMP_KIND_ENVELOPE and (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_DECISION
            or operation == MEMBER_OP_SCORE_SAMPLES):
        if (operation == MEMBER_OP_SCORE_SAMPLES and (call[].flags & MEMBER_FAMILY_QUERY) != 0
                and call[].block == _MCD_QUERY_MAHALANOBIS):
            # `mahalanobis(X)` named by its schema query (lane P3-M-XDEC: the C library's and the Mojo API's form of
            # the public door's flag)
            call[].flags |= XDECOMP_MCD_MAHALANOBIS
        var mahalanobis = operation == MEMBER_OP_SCORE_SAMPLES and (call[].flags & XDECOMP_MCD_MAHALANOBIS) != 0
        if slot[].words[4] <= 0.0 and not mahalanobis:
            # MinCovDet (contamination word 0): scikit-learn's own failure, the class has no such method
            raise Error("AttributeError: 'MinCovDet' object has no attribute '" + (
                String("predict") if operation == MEMBER_OP_PREDICT else (
                    String("decision_function") if operation == MEMBER_OP_DECISION else String("score_samples")))
                + "'")
        _query_mcd(slot, call, operation)
    elif (kind == XDECOMP_KIND_ENVELOPE and operation == MEMBER_OP_SCORE
            and (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].block == _MCD_QUERY_ERROR_NORM):
        # lane w520-s3a: `error_norm(comp_cov, ...)` named by its schema query, MinCovDet's and EllipticEnvelope's
        _error_norm_mcd(slot, call)
    elif (kind == XDECOMP_KIND_ENVELOPE and operation == MEMBER_OP_SCORE
            and (slot[].words[4] == 0.0 or (call[].flags & XDECOMP_MCD_MAHALANOBIS) != 0)):
        _score_mcd(slot, call)
    elif (kind == XDECOMP_KIND_ENVELOPE and operation == MEMBER_OP_TRANSFORM
            and (call[].flags & MEMBER_FAMILY_QUERY) != 0
            and (call[].block == _MCD_QUERY_CORRECT or call[].block == _MCD_QUERY_REWEIGHT)):
        _step_mcd(slot, call)  # lane w1107: correct_covariance(data), reweight_covariance(data)
    elif (kind == XDECOMP_KIND_ENVELOPE and operation == MEMBER_OP_TRANSFORM
            and (call[].flags & (MEMBER_DERIVED | MEMBER_FAMILY_QUERY)) != 0):
        # MEMBER_DERIVED block 1 (the public door), or the schema's query 1 (`get_precision`, lane P3-M-XDEC)
        _derived_mcd(slot, call)
    elif kind == XDECOMP_KIND_ENVELOPE and (operation == MEMBER_OP_TRANSFORM
            or operation == MEMBER_OP_INVERSE_TRANSFORM):
        member_unsupported(_name(slot), operation)
    elif kind == XDECOMP_KIND_LDA and (operation == MEMBER_OP_TRANSFORM or operation == MEMBER_OP_SCORE):
        var lda_op = _LDA_TRANSFORM
        if operation == MEMBER_OP_SCORE:
            # perplexity: the public door's flag, or the schema's query 1 (lane P3-M-XDEC)
            var perplexity = (call[].flags & XDECOMP_LDA_PERPLEXITY) != 0 or (
                (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].block == _LDA_QUERY_PERPLEXITY)
            lda_op = _LDA_PERPLEXITY if perplexity else _LDA_SCORE
        _query_lda(slot, call, lda_op)
    elif kind == XDECOMP_KIND_LDA and operation == MEMBER_OP_PARTIAL_FIT:
        _partial_lda(slot, call)
    elif kind == XDECOMP_KIND_LDA and operation == MEMBER_OP_INVERSE_TRANSFORM:
        member_unsupported(_name(slot), operation)
    elif kind == XDECOMP_KIND_MDS and (operation == MEMBER_OP_TRANSFORM or operation == MEMBER_OP_INVERSE_TRANSFORM):
        # scikit-learn's own failure: MDS has no transform (round b: its words).
        raise Error("AttributeError: 'MDS' object has no attribute '"
                    + ("transform" if operation == MEMBER_OP_TRANSFORM else "inverse_transform") + "'")
    elif kind == XDECOMP_KIND_CMDS and (operation == MEMBER_OP_TRANSFORM or operation == MEMBER_OP_INVERSE_TRANSFORM):
        # scikit-learn's own failure: ClassicalMDS has no transform (the public class has none either).
        raise Error("AttributeError: 'ClassicalMDS' object has no attribute '"
                    + ("transform" if operation == MEMBER_OP_TRANSFORM else "inverse_transform") + "'")
    elif kind == XDECOMP_KIND_ISOMAP and operation == MEMBER_OP_TRANSFORM:
        _query_iso(slot, call)
    elif (kind == XDECOMP_KIND_ISOMAP and operation == MEMBER_OP_SCORE and (call[].flags & MEMBER_FAMILY_QUERY) != 0
            and call[].block == _ISO_QUERY_RECONSTRUCTION):
        # `reconstruction_error()` named by its schema query (lane P3-M-XDEC): the same RUN as the public door's
        # XDECOMP_ISO_RECON transform, its scalar in `call.value` (a SCORE's scalar), no X
        call[].value = _iso_reconstruction_error(slot, call)
    elif kind == XDECOMP_KIND_LLE and operation == MEMBER_OP_TRANSFORM:
        _query_lle(slot, call)
    elif _is_mani(kind) and operation == MEMBER_OP_INVERSE_TRANSFORM:
        member_unsupported(_name(slot), operation)
    elif kind == XDECOMP_KIND_FA and operation == MEMBER_OP_TRANSFORM:
        if (call[].flags & (MEMBER_DERIVED | MEMBER_FAMILY_QUERY)) != 0:
            # MEMBER_DERIVED block 1 / 2 (the public door), or the schema's queries 1 `get_covariance` and 2
            # `get_precision` (lane P3-M-XDEC): the same `call.block` codes
            _derived_fa(slot, call)
        else:
            _query_fa(slot, call, _FA_TRANSFORM)
    elif kind == XDECOMP_KIND_FA and operation == MEMBER_OP_SCORE_SAMPLES:
        _query_fa(slot, call, _FA_SCORE_SAMPLES)
    elif kind == XDECOMP_KIND_FA and operation == MEMBER_OP_SCORE:
        _query_fa(slot, call, _FA_SCORE)
    elif (kind == XDECOMP_KIND_IPCA and operation == MEMBER_OP_TRANSFORM
            and (call[].flags & MEMBER_FAMILY_QUERY) != 0):
        # the schema's queries 1 `get_covariance` and 2 `get_precision` (lane w530-t16): no X; a transform without
        # the query flag pays this one flag test
        _derived_ipca(slot, call)
    elif kind != XDECOMP_KIND_FA and (operation == MEMBER_OP_TRANSFORM or operation == MEMBER_OP_INVERSE_TRANSFORM):
        var inverse = operation == MEMBER_OP_INVERSE_TRANSFORM
        if kind == XDECOMP_KIND_NMF or (kind == XDECOMP_KIND_MBNMF and inverse):
            _query_nmf(slot, call, inverse)  # W components_ is one body
        elif kind == XDECOMP_KIND_MBNMF:
            _transform_nmf_batch(slot, call)
        elif _is_rp(kind):
            _query_rp(slot, call, inverse)
        elif kind == XDECOMP_KIND_ICA:
            _query_ica(slot, call, inverse)
        elif _is_kit(kind):
            _query_kit(slot, call, inverse)
        else:
            _query(slot, call, inverse)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)  # (XDECOMP_DEVICE_RELEASE is answered by `_xdecomp_member` before the lookup)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot), operation)


def xdecomp_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the XDecomp family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var handed = member_is_handoff(call[].x)  # (lane w925: every operation; one compare for a host X)
        var saved = MemberHandoffSaved(call[].x, call[].flags)
        var dst = MemberHandedDst(call, operation, "XDECOMP", True)  # (lane w1042; one compare for a host dst)
        var word = 0
        var done = False
        try:
            if dst.predicts:
                # (lane w1433: EllipticEnvelope's -1 and 1 in an int32 slot, `_mcd_labels`; no other kind here predicts)
                if not (operation == MEMBER_OP_PREDICT and dst.open_codes(call)):
                    dst.refuse(_name(_STORE.state(call[].state)), operation == MEMBER_OP_PREDICT)
                    dst.open_slot(call)
            if handed:
                _handed_enter(call, operation)
            word = _xdecomp_member(operation, address)
            done = True
        finally:
            if handed:
                saved.restore(call)
            dst.close(call, done)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
