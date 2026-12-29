# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`fast` on NVIDIA and AMD for the classical families: the Apple-measured FAST routes as the fast default
(lane fast-classical, 2026-12-02; Andrew 2026-12-02: no A/B, what is known faster is THE fast path).

The `fast` set of NVIDIA and AMD (`bindings/merged_build.sh`, no `-D MOJOLEARN_NUMERIC_IDENTICAL`, so
`GLOBAL_NUMERIC_MODE == NUMERIC_FAST`) compiles many classical FAST routes behind
`GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU`. Off Apple those gates are False, so the
NVIDIA and AMD `fast` binaries run the older route of the identical algorithm (and, where the identical
column has since been given a faster `GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL` route, a route slower
than `identical` itself: eigh is the Jacobi in `fast` on an L40S, the tridiagonal route in `identical`).

Each constant below opens ONE such route on the NVIDIA and AMD columns of the `fast` set, by default (fast
default by reasoning, Andrew 2026-12-02, no A/B): the route won its Apple measurement against the very
algorithm the NVIDIA/AMD fast build runs today, it keeps FP32 accumulation, the same estimator and the same
stopping rule. Every route opened here was read for Apple-only constructs before it was listed: none uses
an AIR intrinsic, a simdgroup matrix, unified-memory zero copy or a 32-lane warp assumption without a
block barrier (the zero-copy MiniBatchKMeans input and every other Apple-only sibling keep their own
`TARGET_HAS_APPLE_GPU` term). The kernels are the Apple-measured FAST kernels unchanged.

The decision lives here, in this fast-only module; each shared file carries only the dispatch term
`or CF_<NAME>` on its existing FAST gate, so the identical body of that file is byte-for-byte unchanged.

`identical` is untouched: every constant here is False when `GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL`
(the identical set, the CPU column and a `-D MOJOLEARN_MODE_FAST_ROWS` build alike), so the identical
binaries compile the same constants as before.

    constant                             opens (gate, file)                                   estimators
    CF_EIGH_TRIDIAG                      EIGH_FAST_TRIDIAG, x_decomp/eigh_tridiag.mojo        eigh, PCA(covariance_eigh), KernelPCA dense, ...
    CF_QN_BLOCKS                         QN_FAST_BLOCKS, glm/impl/qn/glm_base.mojo            LogisticRegression (binary), LinearSVC, LinearSVR
    CF_QN_LSVR                           QN_FAST_APPLE (slim, line-search batch, fused,       LogisticRegression (binary), LinearSVC, LinearSVR
                                                tiled, device convergence), glm_base.mojo
    CF_QN_XTDZ                           QN_FAST_XTDZ / QN_FAST_COALESCED, glm_base.mojo      LogisticRegression (multinomial), every QN gradient
    CF_RIDGE_GRAM                        XL_RIDGE_FAST_GRAM, x_linear/fast_gram.mojo          Ridge, RidgeClassifier, RidgeCV (k-fold)
    CF_HUBER_LBFGS                       HUBER_DEVICE_LBFGS, x_linear/huber_fast.mojo         HuberRegressor
    CF_RBF_RESIDENT                      KM_FAST_RBF_RESIDENT, kernel_methods/rbf_resident     RBFSampler.fit_transform
    CF_MINIBATCH_DEV                     MINIBATCH_FAST_DEV, x_cluster/minibatch_fast.mojo    MiniBatchKMeans
    CF_UMAP_FUSED_EPOCH                  UMAP_FUSED_EPOCH, umap/optimizer_fast.mojo           UMAP (2 or 3 components)

Quality: FP32 accumulation everywhere, the same estimator and stopping rule; the Apple outcome of each
route is cited beside its gate.
"""
from std.sys.compile import is_defined
from checks.mode_policy import FAST_BUILD
from core.accelerator_target import TARGET_HAS_AMD_GPU, TARGET_HAS_APPLE_GPU, TARGET_HAS_NVIDIA_GPU

#: The NVIDIA and AMD columns of the `fast` set: never Apple (its routes are already on), never the host
#: column, never an identical build.
comptime CLASSICAL_FAST_NVAMD = (
    FAST_BUILD
    and (TARGET_HAS_NVIDIA_GPU or TARGET_HAS_AMD_GPU)
    and not TARGET_HAS_APPLE_GPU
    and not is_defined["MOJOLEARN_COLUMN_CPU"]()
)

comptime CF_EIGH_TRIDIAG = CLASSICAL_FAST_NVAMD
comptime CF_QN_BLOCKS = CLASSICAL_FAST_NVAMD
comptime CF_QN_LSVR = CLASSICAL_FAST_NVAMD
comptime CF_QN_XTDZ = CLASSICAL_FAST_NVAMD
comptime CF_RIDGE_GRAM = CLASSICAL_FAST_NVAMD
comptime CF_HUBER_LBFGS = CLASSICAL_FAST_NVAMD
comptime CF_RBF_RESIDENT = CLASSICAL_FAST_NVAMD
comptime CF_MINIBATCH_DEV = CLASSICAL_FAST_NVAMD
comptime CF_UMAP_FUSED_EPOCH = CLASSICAL_FAST_NVAMD


# ---------------------------------------------------------------------------------------------------------------
# Pass 2 (lane fast-2-classical, 2026-12-02; Andrew 2026-12-02: no A/B, what is known faster is THE fast path).
#
# (a) Routes `identical` runs on NVIDIA and AMD that are faster than what the fast set ran there: device steps for
#     host loops, one wait for several, resident kits for download/upload pairs, radix sorts for all-pairs rank
#     counts, fused or pruned launches. Each gate is `GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or CF_<GATE>`: fast
#     takes the faster of identical's route and its own. Opened only where the route is plumbing or a parallel form
#     (no pinned fold or soft-double arithmetic is opened: those stay identical-only), and only where no fast-only
#     route at the same site wins first.
# (b) Apple-measured FAST routes whose kernels were read for Apple-only constructs (AIR intrinsics, simdgroup MMA,
#     unified-memory zero copy, lane-synchronous 32-wide code without a barrier) and have none: block barriers and
#     atomics only. Kept Apple-only (not opened): every simdgroup-MMA route (fast_mma_knn / _eps / _boruvka,
#     MCD_BATCH_MMA), the zero-copy inputs (MBK_ZEROCOPY, BISECT_FAST_ZEROCOPY), the AIR-barrier OCSVM step,
#     LANCZOS_FAST (32-lane warp sum per row), the SVC/SVM width-unrolled kernels (never compiled for NVPTX/AMDGPU),
#     Apple tuning constants (HW_EST_FAST_BLOCK, tsne RTB, HDB_FAST_APPLE launch bounds) and every opt-in AFCL card.
# Same rule as pass 1: True only on the NVIDIA and AMD columns of the fast set; False in every identical build and on
# the host column, so the identical binaries compile the same constants as before.
#
#   (a) identical-only route opened                 file
#     CF_IDN_CHOL_ONE_WAIT                   cholesky/checks/potrf.mojo
#     CF_KNN_IDN_DIRECT_RELABEL              neighbors/impl/selection/knn.mojo
#     CF_IDN_BOOT_SELECT                     resample/order_select.mojo
#     CF_KNN_IDN_VOTE_CACHE                  neighbors/impl/knn/knn.mojo
#     CF_PCA_RR_EIGH                         decomposition/pca_rr_switch.mojo
#     CF_TSVD_ONE_UPLOAD                     decomposition/estimator.mojo
#     CF_IDN_AP_R_TOP2                       x_cluster/device_ops.mojo
#     CF_IDN_AP_DEVICE_CONV                  x_cluster/device_ops.mojo
#     CF_IDN_BGMM_MOMENTS_POOL               x_cluster/device_ops.mojo
#     CF_IDN_OPTICS_FUSED_STEP               x_cluster/device_post.mojo
#     CF_SVM_IDN_NAN_SCAN_ONE                svm/impl/smosolver.mojo
#     CF_IDN_MST_ON                          hierarchy/impl/sparse/solver/detail/mst_kernels.mojo
#     CF_IDN_DENDRO_RADIX_SORT               hierarchy/impl/cluster/detail/dendrogram_device.mojo
#     CF_IDN_DENDRO_UNION                    hierarchy/impl/cluster/detail/dendrogram_device.mojo
#     CF_MBK_IDN_RESIDENT                    x_cluster/minibatch_ptr.mojo
#     CF_IDN_BISECT_DEVICE_SCORES            x_cluster/bisect.mojo
#     CF_IDN_BISECT_DEVICE_CENTER            x_cluster/bisect.mojo
#     CF_IDN_LABEL                           x_prep/label_fast.mojo
#     CF_IDN_NB_ONEPASS                      x_prep/blocked.mojo
#     CF_IDN_NB_CSR_DENSE                    x_prep/blocked.mojo
#     CF_IDN_NB_CSR                          x_prep/fastnb_csr.mojo
#     CF_IDN_NB_CAT_ATOMIC                   x_prep/fastnb.mojo
#     CF_IDN_XPREP_RADIX                     x_prep/dradix.mojo
#     CF_IDN_DRADIX_RANGE_PASSES             x_prep/dradix.mojo
#     CF_IDN_RR_EIGH                         x_prep/host/rr_eigh_host.mojo
#     CF_GP_IDN_PRESCALE                     gaussian_process/checks/kernels.mojo
#     CF_GP_IDN_VAR_SEG                      gaussian_process/gp_var_seg.mojo
#     CF_IVF_IDN_DEVICE_FINITE               ivf/impl/neighbors/ivf_flat/ivf_finite_device.mojo
#     CF_IVF_IDN_DEVICE_SCALE                ivf/impl/neighbors/ivf_flat/ivf_flat_build.mojo
#     CF_IVF_IDN_DEVICE_SQRT                 ivf/impl/neighbors/ivf_flat/ivf_flat_search.mojo
#     CF_IDN_DBSCAN_COSINE_DEVICE            dbscan/estimator.mojo
#     CF_IDN_DBSCAN_DIRECT_OUT               dbscan/estimator.mojo
#     CF_IDN_DBSCAN_CC_GATED                 dbscan/impl/sparse/detail/csr.mojo
#     CF_IDN_DBSCAN_RBC_DEAD_READS           dbscan/impl/runner.mojo
#     CF_IDN_DBSCAN_DIRECT_CORE_OUT          dbscan/impl/dbscan.mojo
#     CF_LANCZOS_ID_DEV                      spectral/impl/sparse/solver/detail/lanczos.mojo
#     CF_IDN_SPECTRAL_VECS_DEVICE            spectral/impl/sparse/solver/detail/lanczos.mojo
#     CF_IDN_SPECTRAL_LABELS_DEVICE          spectral/impl/labels_device.mojo
#     CF_LABELS_DEVICE_BASE                  core/label_device_steps.mojo
#     CF_IDN_KMEANS_INIT_PSI_DEVICE          cluster/impl/detail/kmeans.mojo
#     CF_IDN_SEG_RADIX8                      core/segmented_sort.mojo
#     CF_IDN_ANN_KNN_PRUNE                   x_ann/knn_device.mojo
#     CF_IDN_SVGP_B_FP32_GATED               x_neighbors/svgp_b32_gate.mojo
#     CF_IDN_TRUST_DEV                       metrics/impl/stats/detail/trustworthiness_score.mojo
#     CF_IDN_TRUST_NO_STAGE                  metrics/impl/stats/detail/trustworthiness_score.mojo
#     CF_IDN_SIL_NO_WAIT                     metrics/impl/stats/detail/batched/silhouette_score.mojo
#     CF_XN_KNN_IDN                          x_neighbors/iter_device.mojo
#     CF_LP_IDN_RESIDENT                     x_neighbors/iter_device.mojo
#     CF_NC_FIT_LEAN_IDN                     x_neighbors/nan_cells_device.mojo
#     CF_IDN_CD_RESIDENT                     x_decomp/resident.mojo
#     CF_IDN_SVD_RESIDENT                    x_decomp/resident.mojo
#     CF_IDN_LU_RESIDENT                     x_decomp/resident.mojo
#     CF_IDN_CODE_RESIDENT                   x_decomp/resident.mojo
#     CF_IDN_EIGH_RESIDENT                   x_decomp/resident.mojo
#     CF_IDN_LU_RESIDENT_PAIR                x_decomp/s_linalg_fast.mojo
#     CF_IDN_XD_SWEEP                        x_decomp/device.mojo
#     CF_IDN_QR_R_DIRECT                     x_decomp/device.mojo
#     CF_IDN_HDB_ON                          hdbscan/impl/detail/idn_switches.mojo
#     CF_IDN_SMR_RADIX_RANK                  hdbscan/impl/cluster/detail/sparse_mr_mst.mojo
#     CF_TS_WY_PAIR                          x_decomp/tsqr_core.mojo
#     CF_TS_TREE_PAR                         x_decomp/tsqr_core.mojo
#     CF_RSVD_IDN_TSQR_ORTHO                 x_decomp/tsqr_core.mojo
#     CF_SELECT_D_IDN                        tsa/impl/select_d_fast.mojo
#     CF_KPSS_ONE_WAIT                       tsa/impl/select_d_fast.mojo
#     CF_KPSS_SCAN_BLOCKED                   tsa/impl/timeSeries/stationarity.mojo
#   (b) Apple-measured route opened                 file
#     CF_PREP_FAST_MINMAX                    preprocessing/minmax.mojo
#     CF_CHOL_FAST_DEVIO                     cholesky/estimator.mojo
#     CF_KM_FAST_PTR_IN                      kernel_methods/estimator.mojo
#     CF_LU_FAST_STEP1                       x_decomp/lu_fast.mojo
#     CF_KALMAN_LL_ONLY                      arima/impl/batched_kalman.mojo
#     CF_KALMAN_FAST_EVAL_WS                 arima/impl/batched_kalman.mojo
#     CF_ARIMA_FAST_SEARCH_REUSE             arima/impl/fast_order_search.mojo
#     CF_X0_FAST_LS                          arima/impl/estimate_x0.mojo
#     CF_X_PREP_POOL_ARENA                   x_prep/device.mojo
#     CF_PAR_STAGES                          x_prep/device.mojo
#     CF_DEC_TILE                            x_prep/device.mojo
#     CF_RR_EIGH                             x_prep/device.mojo
#     CF_MI_FA                               x_prep/device.mojo
#     CF_CAT_CLS2_PACK                       x_prep/cat_cls2.mojo
#     CF_SELECT_FAST_APPLE                   x_prep/select_fast.mojo
#     CF_PREP2_FAST                          x_prep/fastprep2.mojo
#     CF_PREP3_FAST_APPLE                    x_prep/prep3.mojo
#     CF_PT_SCORE_STABLE                     x_prep/pt_center.mojo
#     CF_MULTIOUT_RIDGE                      glm/impl/ridge_multi.mojo
#     CF_MEANSHIFT_FAST_GRID                 x_cluster/meanshift_fast.mojo
#     CF_SGDOC_FAST_TAIL                     x_linear/device.mojo
#     CF_XL_LARS_FAST_GRAM                   x_linear/device.mojo
#     CF_X_LINEAR_GRAM_SSE                   x_linear/bayes.mojo
#     CF_C1_FAST_APPLE                       x_linear/cls1_fast.mojo
#     CF_LDA_FUSED_SS                        x_decomp/lda_fast.mojo
#     CF_DECOMP_FAST_LASSO_GRP               x_decomp/lasso_grp.mojo
#     CF_FA_FAST_APPLE                       x_decomp/fa_fast.mojo
#     CF_SEG_SUMS_BLOCK_SCAN                 core/segmented_sort.mojo
#     CF_SVGP_GATE_ON                        x_neighbors/iter_device.mojo
#     CF_SVGP_FAST_RBFTILE                   x_neighbors/iter_device.mojo
#     CF_SVGP_FAST_BLKCHOL                   x_neighbors/iter_device.mojo
#     CF_XN_NC_CHUNKED                       x_neighbors/iter_device.mojo
#     CF_XN_KPCA_RESIDENT                    x_neighbors/kapprox_dev.mojo
#     CF_NC_COLMISS_ONLY                     x_neighbors/nan_cells_device.mojo
#     CF_KFEAT_FAST_APPLE                    x_neighbors/kfeat_dev.mojo
#     CF_RESAMPLE_FAST_APPLE                 resample/fast_apple.mojo
#     CF_KDE_FAST_DIRECT_PREP                kde/resident_fit.mojo
#     CF_IVF_FAST_DEVICE_VALIDATE            ivf/impl/neighbors/ivf_flat/ivf_flat_build.mojo
#     CF_ENETCV_GRID                         x_linear/device.mojo (inline, ElasticNetCV/LassoCV)
#     CF_XLINEAR_GRAM_ROUTES                 x_linear/device.mojo (inline, Bayes/ARD/LARS Gram)
#     CF_CLASS_COV_GRID                      x_prep/device.mojo (inline, LDA/QDA class covariance)
#     CF_RIDGE_GRAM (pass 1) also opens the k-fold RidgeCV fold Gram site in x_linear/device.mojo.
comptime CF_IDN_CHOL_ONE_WAIT = CLASSICAL_FAST_NVAMD
comptime CF_KNN_IDN_DIRECT_RELABEL = CLASSICAL_FAST_NVAMD
comptime CF_IDN_BOOT_SELECT = CLASSICAL_FAST_NVAMD
comptime CF_KNN_IDN_VOTE_CACHE = CLASSICAL_FAST_NVAMD
comptime CF_PCA_RR_EIGH = CLASSICAL_FAST_NVAMD
comptime CF_TSVD_ONE_UPLOAD = CLASSICAL_FAST_NVAMD
comptime CF_IDN_AP_R_TOP2 = CLASSICAL_FAST_NVAMD
comptime CF_IDN_AP_DEVICE_CONV = CLASSICAL_FAST_NVAMD
comptime CF_IDN_BGMM_MOMENTS_POOL = CLASSICAL_FAST_NVAMD
comptime CF_IDN_OPTICS_FUSED_STEP = CLASSICAL_FAST_NVAMD
comptime CF_SVM_IDN_NAN_SCAN_ONE = CLASSICAL_FAST_NVAMD
comptime CF_IDN_MST_ON = CLASSICAL_FAST_NVAMD
comptime CF_IDN_DENDRO_RADIX_SORT = CLASSICAL_FAST_NVAMD
comptime CF_IDN_DENDRO_UNION = CLASSICAL_FAST_NVAMD
comptime CF_MBK_IDN_RESIDENT = CLASSICAL_FAST_NVAMD
comptime CF_IDN_BISECT_DEVICE_SCORES = CLASSICAL_FAST_NVAMD
comptime CF_IDN_BISECT_DEVICE_CENTER = CLASSICAL_FAST_NVAMD
comptime CF_IDN_LABEL = CLASSICAL_FAST_NVAMD
comptime CF_IDN_NB_ONEPASS = CLASSICAL_FAST_NVAMD
comptime CF_IDN_NB_CSR_DENSE = CLASSICAL_FAST_NVAMD
comptime CF_IDN_NB_CSR = CLASSICAL_FAST_NVAMD
comptime CF_IDN_NB_CAT_ATOMIC = CLASSICAL_FAST_NVAMD
comptime CF_IDN_XPREP_RADIX = CLASSICAL_FAST_NVAMD
comptime CF_IDN_DRADIX_RANGE_PASSES = CLASSICAL_FAST_NVAMD
comptime CF_IDN_RR_EIGH = CLASSICAL_FAST_NVAMD
comptime CF_GP_IDN_PRESCALE = CLASSICAL_FAST_NVAMD
comptime CF_GP_IDN_VAR_SEG = CLASSICAL_FAST_NVAMD
comptime CF_IVF_IDN_DEVICE_FINITE = CLASSICAL_FAST_NVAMD
comptime CF_IVF_IDN_DEVICE_SCALE = CLASSICAL_FAST_NVAMD
comptime CF_IVF_IDN_DEVICE_SQRT = CLASSICAL_FAST_NVAMD
comptime CF_IDN_DBSCAN_COSINE_DEVICE = CLASSICAL_FAST_NVAMD
comptime CF_IDN_DBSCAN_DIRECT_OUT = CLASSICAL_FAST_NVAMD
comptime CF_IDN_DBSCAN_CC_GATED = CLASSICAL_FAST_NVAMD
comptime CF_IDN_DBSCAN_RBC_DEAD_READS = CLASSICAL_FAST_NVAMD
comptime CF_IDN_DBSCAN_DIRECT_CORE_OUT = CLASSICAL_FAST_NVAMD
comptime CF_LANCZOS_ID_DEV = CLASSICAL_FAST_NVAMD
comptime CF_IDN_SPECTRAL_VECS_DEVICE = CLASSICAL_FAST_NVAMD
comptime CF_IDN_SPECTRAL_LABELS_DEVICE = CLASSICAL_FAST_NVAMD
comptime CF_LABELS_DEVICE_BASE = CLASSICAL_FAST_NVAMD
comptime CF_IDN_KMEANS_INIT_PSI_DEVICE = CLASSICAL_FAST_NVAMD
comptime CF_IDN_SEG_RADIX8 = CLASSICAL_FAST_NVAMD
comptime CF_IDN_ANN_KNN_PRUNE = CLASSICAL_FAST_NVAMD
comptime CF_IDN_SVGP_B_FP32_GATED = CLASSICAL_FAST_NVAMD
comptime CF_IDN_TRUST_DEV = CLASSICAL_FAST_NVAMD
comptime CF_IDN_TRUST_NO_STAGE = CLASSICAL_FAST_NVAMD
comptime CF_IDN_SIL_NO_WAIT = CLASSICAL_FAST_NVAMD
comptime CF_XN_KNN_IDN = CLASSICAL_FAST_NVAMD
comptime CF_LP_IDN_RESIDENT = CLASSICAL_FAST_NVAMD
comptime CF_NC_FIT_LEAN_IDN = CLASSICAL_FAST_NVAMD
comptime CF_IDN_CD_RESIDENT = CLASSICAL_FAST_NVAMD
# (audit w1108a) on Apple's `fast` too, the one constant here that is: its image holds the resident SVD's launches (the ones
# its host-address call makes, and `identical` runs on Metal), and only the capability bit was missing, so a matrix already
# on the device came home and went up again around the solve
comptime CF_IDN_SVD_RESIDENT = FAST_BUILD and (TARGET_HAS_NVIDIA_GPU or TARGET_HAS_AMD_GPU or TARGET_HAS_APPLE_GPU) and not is_defined["MOJOLEARN_COLUMN_CPU"]()
comptime CF_IDN_LU_RESIDENT = CLASSICAL_FAST_NVAMD
comptime CF_IDN_CODE_RESIDENT = CLASSICAL_FAST_NVAMD
comptime CF_IDN_EIGH_RESIDENT = CLASSICAL_FAST_NVAMD
comptime CF_IDN_LU_RESIDENT_PAIR = CLASSICAL_FAST_NVAMD
comptime CF_IDN_XD_SWEEP = CLASSICAL_FAST_NVAMD
comptime CF_IDN_QR_R_DIRECT = CLASSICAL_FAST_NVAMD
comptime CF_IDN_HDB_ON = CLASSICAL_FAST_NVAMD
comptime CF_IDN_SMR_RADIX_RANK = CLASSICAL_FAST_NVAMD
comptime CF_TS_WY_PAIR = CLASSICAL_FAST_NVAMD
comptime CF_TS_TREE_PAR = CLASSICAL_FAST_NVAMD
comptime CF_RSVD_IDN_TSQR_ORTHO = CLASSICAL_FAST_NVAMD
comptime CF_SELECT_D_IDN = CLASSICAL_FAST_NVAMD
comptime CF_KPSS_ONE_WAIT = CLASSICAL_FAST_NVAMD
comptime CF_KPSS_SCAN_BLOCKED = CLASSICAL_FAST_NVAMD
comptime CF_PREP_FAST_MINMAX = CLASSICAL_FAST_NVAMD
comptime CF_CHOL_FAST_DEVIO = CLASSICAL_FAST_NVAMD
comptime CF_KM_FAST_PTR_IN = CLASSICAL_FAST_NVAMD
comptime CF_LU_FAST_STEP1 = CLASSICAL_FAST_NVAMD
comptime CF_KALMAN_LL_ONLY = CLASSICAL_FAST_NVAMD
comptime CF_KALMAN_FAST_EVAL_WS = CLASSICAL_FAST_NVAMD
comptime CF_ARIMA_FAST_SEARCH_REUSE = CLASSICAL_FAST_NVAMD
comptime CF_X0_FAST_LS = CLASSICAL_FAST_NVAMD
comptime CF_X_PREP_POOL_ARENA = CLASSICAL_FAST_NVAMD
comptime CF_PAR_STAGES = CLASSICAL_FAST_NVAMD
comptime CF_DEC_TILE = CLASSICAL_FAST_NVAMD
comptime CF_RR_EIGH = CLASSICAL_FAST_NVAMD
comptime CF_MI_FA = CLASSICAL_FAST_NVAMD
comptime CF_CAT_CLS2_PACK = CLASSICAL_FAST_NVAMD
comptime CF_SELECT_FAST_APPLE = CLASSICAL_FAST_NVAMD
# CF_CALIB_FOLDS deleted 2026-12-05 (lane/audit-num) with x_prep/calib.mojo: its ops had no stager since 2026-10-22.
comptime CF_PREP2_FAST = CLASSICAL_FAST_NVAMD
comptime CF_PREP3_FAST_APPLE = CLASSICAL_FAST_NVAMD
comptime CF_PT_SCORE_STABLE = CLASSICAL_FAST_NVAMD
comptime CF_MULTIOUT_RIDGE = CLASSICAL_FAST_NVAMD
comptime CF_MEANSHIFT_FAST_GRID = CLASSICAL_FAST_NVAMD
comptime CF_SGDOC_FAST_TAIL = CLASSICAL_FAST_NVAMD
comptime CF_XL_LARS_FAST_GRAM = CLASSICAL_FAST_NVAMD
comptime CF_X_LINEAR_GRAM_SSE = CLASSICAL_FAST_NVAMD
comptime CF_C1_FAST_APPLE = CLASSICAL_FAST_NVAMD
comptime CF_LDA_FUSED_SS = CLASSICAL_FAST_NVAMD
comptime CF_DECOMP_FAST_LASSO_GRP = CLASSICAL_FAST_NVAMD
comptime CF_FA_FAST_APPLE = CLASSICAL_FAST_NVAMD
comptime CF_SEG_SUMS_BLOCK_SCAN = CLASSICAL_FAST_NVAMD
comptime CF_SVGP_GATE_ON = CLASSICAL_FAST_NVAMD
comptime CF_SVGP_FAST_RBFTILE = CLASSICAL_FAST_NVAMD
comptime CF_SVGP_FAST_BLKCHOL = CLASSICAL_FAST_NVAMD
comptime CF_XN_NC_CHUNKED = CLASSICAL_FAST_NVAMD
comptime CF_XN_KPCA_RESIDENT = CLASSICAL_FAST_NVAMD
comptime CF_NC_COLMISS_ONLY = CLASSICAL_FAST_NVAMD
comptime CF_KFEAT_FAST_APPLE = CLASSICAL_FAST_NVAMD
comptime CF_RESAMPLE_FAST_APPLE = CLASSICAL_FAST_NVAMD
comptime CF_KDE_FAST_DIRECT_PREP = CLASSICAL_FAST_NVAMD
comptime CF_IVF_FAST_DEVICE_VALIDATE = CLASSICAL_FAST_NVAMD
comptime CF_ENETCV_GRID = CLASSICAL_FAST_NVAMD
comptime CF_XLINEAR_GRAM_ROUTES = CLASSICAL_FAST_NVAMD
comptime CF_CLASS_COV_GRID = CLASSICAL_FAST_NVAMD


# ---------------------------------------------------------------------------------------------------------------
# Pass 3 (lane fast-3-classical, 2026-12-02; Andrew 2026-12-02: no A/B, what is known faster is THE fast path).
#
# Apple-only FAST routes that pass 2 kept back, now opened on the NVIDIA and AMD columns of the fast set after a
# port where one was needed:
#   CF_MCD_BATCH             MCD_BATCH_MMA (x_decomp/mcd_fast.mojo): every MinCovDet / EllipticEnvelope candidate's
#                            C-steps on the device (Apple M3 taxi 70,878 -> 3,587 ms; the win is the batched device
#                            search, the 11 x 11 products are a small share). Off Apple the three batched products
#                            run on `x_decomp/mcd_bgemm.mojo`'s portable tiled FP32 GEMM (shared-memory tiles,
#                            FP32 accumulation, the same split-K by f32 atomics) instead of the simdgroup MMA.
#   CF_LANCZOS_FAST          LANCZOS_FAST, SPMV_WARP, LANCZOS_RESTART_FAST (spectral lanczos.mojo): unpinned block
#                            sums, a warp per long CSR row, the restart as one device sequence. Its block sum and
#                            warp-per-row SpMV now read the hardware warp width (`lanczos_fast_wave.mojo`): 32
#                            lanes on NVIDIA and Apple, 64 on AMD (the 32-lane form double-counted on wave64).
#   CF_SVM_FUSED_UPDATE_F    SVM_FUSED_UPDATE_F (svm/impl/smosolver.mojo): the SMO gradient update with each
#                            kernel value computed where it is used, no nnz x batch tile (one device only, as the
#                            identical fused update). Same width-unrolled shape as `idn_update_f.mojo`, which
#                            already compiles for NVPTX and AMDGPU in the identical set.
#   CF_SVM_RBF_FUSED_TILE    svm/impl/distance/kernel_matrices.mojo DEVIATION 2492: the RBF kernel tile in one
#                            launch (k <= 64) instead of GEMM + epilogue.
#   CF_SVC_FUSED_DECISION    svm/impl/svc_impl.mojo DEVIATION 2493: SVC decision folded into the kernel evaluation,
#                            no tile, no batch loop. (0.8.19's NVPTX/AMDGPU fast hang was the kernel_op cycle, now
#                            gated in svm/multi_gpu.mojo, not these kernels: kernel_matrices.mojo's note.)
#   CF_YETI_FAST_SORT        YETI_FAST_SORT (gbdt/targets/kernel/yeti_rank.mojo): the block kernel's 1024-key sort as
#                            a 32-lane register bitonic + three merge-path passes (Apple -37%). Same bits (distinct
#                            composites). Wave64-safe as written: lanes are `tid % 32`, every shuffle_xor mask is
#                            below 32, so on AMD each 64-lane wave runs two independent 32-lane runs.
#
# Not opened (one line each, also in docs/plans/FAST_PASS_CLASSICAL_2026-12-02.tsv):
#   fast_mma_knn             the L40S matrix-unit k-NN distance A/B was NOISE (MOJOLEARN_NEIGHBORS_FAST_MATRIX_UNITS,
#                            median 0.99, tombstoned) and the Apple kernel's own record says the matrix unit alone did
#                            not help (its win was the selection code); fast_topk_knn is already open.
#   fast_mma_eps             DBSCAN `algorithm='brute'` only (the default ball cover never reaches it); a tensor-core
#                            port needs per-vendor fragment layouts (mma.sync vs MFMA): design needed.
#   fast_mma_boruvka /       SL_FAST_BORUVKA was chosen for Apple's allocation limit, not measured faster than the
#   SL_FAST_BORUVKA          device MST NVIDIA/AMD fast already runs (CF_IDN_MST_ON, CF_IDN_HDB_ON); its MMA filter
#                            needs the same tensor-core port: design needed.
#   fft / signal             no vendor FFT in MAX: waits on Modular.
comptime CF_MCD_BATCH = CLASSICAL_FAST_NVAMD
comptime CF_LANCZOS_FAST = CLASSICAL_FAST_NVAMD
comptime CF_SVM_FUSED_UPDATE_F = CLASSICAL_FAST_NVAMD
comptime CF_SVM_RBF_FUSED_TILE = CLASSICAL_FAST_NVAMD
comptime CF_SVC_FUSED_DECISION = CLASSICAL_FAST_NVAMD
comptime CF_YETI_FAST_SORT = CLASSICAL_FAST_NVAMD
#: The fast forms of the binary64 word operations (core/d64_words_fast.mojo, fast-only) in NVIDIA and AMD kernels
#: (fast default by reasoning, 2026-12-03, no A/B: Andrew 2026-12-02). The constant is here, in the table every build
#: reads, so that core/d64_words.mojo and core/d64_math.mojo name the fast-only module only inside the branch it gates.
comptime CF_D64_DEVICE_NATIVE = CLASSICAL_FAST_NVAMD
