"""THE DECOMP LANE'S HOST SURFACE FRAGMENT.

Owned by the `decomp` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The names this lane may declare are its own:

  GPU_BINDINGS          ("_mojolearn_x_decomp",) once bindings/build_x_decomp.sh builds
                        it; every packaging list then carries it
                        (`host_surface.py --expansion-gpu-bindings`)
  FAMILIES              (dict(family="x_decomp", binding="_mojolearn_x_decomp_host",
                        routes="_mojolearn_x_decomp", ...),), the same keys as a
                        family in host_surface.FAMILIES
  TRAINING_LANE_NAMES   {lane: "the name the docs use"} for the family's training_lanes
  PUBLIC_PENDING_LANES  {lane: "no reference"} until a release record admits it
"""
GPU_BINDINGS = ("_mojolearn_x_decomp",)
FAMILIES = (
    dict(
        family="x_decomp",
        binding="_mojolearn_x_decomp_host",
        routes="_mojolearn_x_decomp",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("x-decomp-ipca", "x-decomp-grp", "x-decomp-srp", "x-decomp-nmf", "x-decomp-fastica", "x-decomp-factor-analysis", "x-decomp-spectral-rbf", "x-decomp-lu", "x-decomp-lstsq-rsvd", "x-decomp-pls", "x-decomp-dict-learning", "x-decomp-sparse-pca", "x-decomp-lda", "x-decomp-manifold", "x-decomp-robust-cov", "x-decomp-als", "x-decomp-pca-randomized", "x-decomp-umap-options",
                        # lane eigh-wide-fixtures (2026-10-13): eigh at n = 72 and 128
                        "x-decomp-eigh-wide-linalg", "x-decomp-eigh-wide-fastica", "x-decomp-eigh-wide-rotation", "x-decomp-eigh-wide-factor-analysis", "x-decomp-eigh-wide-mincovdet", "x-decomp-eigh-wide-kpca",
                        # lane run-sabotage-arms (2026-10-21): a sketch wider than the rank
                        "x-decomp-rsvd-rank-deficient",
                        # lane verify-coverage-20261024: the public sparse_encode function
                        # (tools/identity_lanes/public_gap_methods.py)
                        "public-sparse-encode",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "check-generic-decomp",
                        "fn-jl-min-dim",
                        "fn-lstsq",
                        "fn-lu-factor",
                        "fn-lu-solve",
                        "fn-randomized-svd",
                        "fn-solve",
                        "fn-sparse-encode",
                        "generic-attrs-decomp",
                        "generic-digest-decomp",
                        "generic-params-decomp",
                        "generic-pickle-decomp",
                        "m-isomap-reconstruction-error",
                        "m-robust-cov-methods",
                        "x-decomp-dict-learning-inverse",
                        "x-decomp-factor-analysis-score",
                        "x-decomp-ipca-fit-calls",
                        "x-decomp-lda-fit-calls",
                        "x-decomp-lda-perplexity",
                        "x-decomp-pls-fit-calls",
                        "x-decomp-robust-cov-fit-predict",
                        "x-decomp-sparse-pca-fit-calls",
                        "x-decomp-srp-fit-calls",
                        # lane sc-sparse-pca-1 (2026-11-28): PCA / TruncatedSVD on a CSR X; the CPU route is
                        # this binding's tsvd_decomp_native_api_v1 (_native_pca_bridge pca_csr_cpu_decomp).
                        # RECORD OWED: the release's one verification records it
                        "x-decomp-pca-csr",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("IncrementalPCA", "GaussianRandomProjection", "SparseRandomProjection", "NMF", "FastICA", "FactorAnalysis", "SpectralEmbedding", "lu_factor", "lstsq", "PLSRegression", "PLSCanonical", "CCA", "DictionaryLearning", "MiniBatchDictionaryLearning", "SparsePCA", "MiniBatchSparsePCA", "LatentDirichletAllocation", "Isomap", "MDS", "ClassicalMDS", "LocallyLinearEmbedding", "MinCovDet", "EllipticEnvelope", "AlternatingLeastSquares", "SparseCoder"),
        display="the decomposition and linear algebra expansion",
        host_modules=("x_decomp/host.mojo", "x_decomp/select_ops.mojo", "x_decomp/nmf.mojo", "x_decomp/ica.mojo", "x_decomp/fa_em.mojo", "x_decomp/rotation.mojo", "x_decomp/chi2.mojo", "x_decomp/als.mojo", "x_decomp/mds.mojo", "x_decomp/lle_iter.mojo", "x_decomp/pls.mojo", "x_decomp/lda_fit.mojo", "x_decomp/dictl.mojo", "x_decomp/lanczos_host.mojo", "x_decomp/mds_iso.mojo", "x_decomp/host_simd.mojo", "x_decomp/host_graph.mojo", "x_decomp/host_qr.mojo", "x_decomp/tsqr_host.mojo", "x_decomp/tsqr_core.mojo", "x_decomp/qr_sliced.mojo", "x_decomp/qr_sliced_host.mojo", "x_decomp/host_lda.mojo", "x_decomp/host_ew.mojo", "x_decomp/cells.mojo", "x_decomp/api.mojo", "x_decomp/exec_trait.mojo", "x_decomp/kit.mojo", "x_decomp/mcd.mojo", "x_decomp/lda_online.mojo", "x_decomp/moves.mojo", "x_decomp/graph_cells.mojo", "x_decomp/graph_host.mojo"),
        exports=(
            "x_decomp_host_numeric_mode", "x_decomp_host_vendor", "x_decomp_host_column", "x_decomp_host_sabotage",
            "x_decomp_gemm", "x_decomp_ew", "x_decomp_colsum", "x_decomp_rowsum", "x_decomp_sqdist",
            "x_decomp_rand", "x_decomp_lu", "x_decomp_lu_solve", "x_decomp_ols_tsqr_r", "x_decomp_idn_flags", "x_decomp_eigh", "x_decomp_orth", "x_decomp_orth_diag", "x_decomp_svd", "x_decomp_lasso_rows", "x_decomp_omp_rows", "x_decomp_lars_rows", "x_decomp_lu_aux", "x_decomp_absmax_sign", "x_decomp_geqrf", "x_decomp_orgqr",
            # lane apple-fast-py2mojo-decomp (2026-10-03): the rest of the module's data path
            # lane cpu2-l8-decomp (2026-10-04): exact select reductions, the small stable order
            "x_decomp_order_small",
            "x_decomp_numeric_mode", "x_decomp_vendor",
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source
            # lane entangled-mkit (2026-11-12): the Isomap / LLE graph builds (lane hr2-graph-embed),
            # the Lanczos steps and T solve, the MDS / LLE solver drivers (lane py-runtime-b),
            # barycenter_rows, lle_apply, lle_local, trisolve, dsum_sq and order_f are x_decomp
            # table operations (x_decomp/descriptor_mani_schema.mojo): no Python export.
            # lane mca2-decomp-a (2026-10-22): TruncatedSVD(algorithm='randomized').fit, one driver
            "x_decomp_tsvd_randomized", "x_decomp_ipca_fit", "x_decomp_ipca_partial", "x_decomp_ipca_project",
            "x_decomp_nmf_fit", "x_decomp_nmf_inverse",
            # lane dw-decomp (2026-11-21): the FastICA, FactorAnalysis, LatentDirichletAllocation and
            # random projection drivers are x_decomp table operations (XD_ICA_FIT .. XD_RP_PROJECT):
            # no Python export.
            # manifest sync (ne-fix-tests-b, 2026-11-07): the native API version marker
            "x_decomp_native_api_v1", "tsvd_decomp_native_api_v1", "nmf_native_api_v1", "ipca_native_api_v1", "kpca_decomp_native_api_v1",
            # lane n9 (2026-11-09, the Lanczos T solve). The m3 public randomized_svd driver and the
            # solver doors above (lu_gesv, mcd, gather, topn_desc, chi2_quantile, consistency_factor,
            # als_fit, pls_fit, dict_learning, dict_minibatch) are x_decomp table operations since
            # lane pyout-decomp-linalg (2026-11-11): no Python export.
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the decomp expansion lane's CPU route (lane/algos-decomp).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {"public-sparse-encode": "sparse_encode (threshold, lasso_cd, omp)", "x-decomp-rsvd-rank-deficient": "randomized SVD of a rank-deficient matrix", "x-decomp-umap-options": "UMAP options", "x-decomp-pca-randomized": "PCA/TruncatedSVD randomized", "x-decomp-als": "AlternatingLeastSquares", "x-decomp-robust-cov": "MinCovDet", "x-decomp-manifold": "Isomap", "x-decomp-lda": "LatentDirichletAllocation", "x-decomp-sparse-pca": "SparsePCA", "x-decomp-dict-learning": "DictionaryLearning", "x-decomp-pls": "PLSRegression", "x-decomp-lstsq-rsvd": "lstsq", "x-decomp-lu": "lu_factor", "x-decomp-spectral-rbf": "SpectralEmbedding", "x-decomp-factor-analysis": "FactorAnalysis", "x-decomp-fastica": "FastICA", "x-decomp-nmf": "NMF", "x-decomp-ipca": "IncrementalPCA", "x-decomp-grp": "GaussianRandomProjection",
                       "x-decomp-srp": "SparseRandomProjection",
                       "x-decomp-eigh-wide-linalg": "linalg.eigh at n >= 64",
                       "x-decomp-eigh-wide-fastica": "FastICA at 64 or more components",
                       "x-decomp-eigh-wide-rotation": "FactorAnalysis rotations at 64 or more components",
                       "x-decomp-eigh-wide-factor-analysis": "FactorAnalysis with fewer rows than features at 64 or more features",
                       "x-decomp-eigh-wide-mincovdet": "MinCovDet at 64 or more features",
                       "x-decomp-eigh-wide-kpca": "KernelPCA dense solver at 64 or more samples",
    # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table (RECORD OWED)
    "check-generic-decomp": "estimator.check across devices for every public decomposition and manifold class",
    "fn-jl-min-dim": "johnson_lindenstrauss_min_dim",
    "fn-lstsq": "lstsq on host and device-resident inputs",
    "fn-lu-factor": "lu_factor on host and device-resident inputs",
    "fn-lu-solve": "lu_solve on host and device-resident inputs",
    "fn-randomized-svd": "randomized_svd on host and device-resident inputs",
    "fn-solve": "solve on host and device-resident inputs",
    "fn-sparse-encode": "sparse_encode on host and device-resident inputs",
    "generic-attrs-decomp": "the fitted attributes and properties of every public decomposition and manifold class",
    "generic-digest-decomp": "digest_ and training_digest_ of every public decomposition and manifold class",
    "generic-params-decomp": "get_params, set_params and clone round trips of every public decomposition and manifold class",
    "generic-pickle-decomp": "pickle, deepcopy and clone-refit round trips of every public decomposition and manifold class",
    "m-isomap-reconstruction-error": "Isomap: reconstruction_error",
    "m-robust-cov-methods": "MinCovDet, EllipticEnvelope: public methods",
    "x-decomp-dict-learning-inverse": "DictionaryLearning, MiniBatchDictionaryLearning, SparseCoder: inverse_transform",
    "x-decomp-factor-analysis-score": "FactorAnalysis: score",
    "x-decomp-ipca-fit-calls": "IncrementalPCA: fit call forms",
    "x-decomp-lda-fit-calls": "LatentDirichletAllocation: fit call forms",
    "x-decomp-lda-perplexity": "LatentDirichletAllocation: perplexity",
    "x-decomp-pls-fit-calls": "PLSRegression, PLSCanonical, CCA: fit call forms",
    "x-decomp-robust-cov-fit-predict": "EllipticEnvelope: fit_predict",
    "x-decomp-sparse-pca-fit-calls": "SparsePCA, MiniBatchSparsePCA: fit call forms",
    "x-decomp-srp-fit-calls": "SparseRandomProjection: fit call forms",
    # lane sc-sparse-pca-1 (2026-11-28, RECORD OWED)
    "x-decomp-pca-csr": "PCA, TruncatedSVD: CSR input without densifying",}
PUBLIC_PENDING_LANES = {"x-decomp-rsvd-rank-deficient": "unwatched",
                        "public-sparse-encode": "unwatched",
                        # lane sc-sparse-pca-1 (2026-11-28): new lane; RECORD OWED (the next release record)
                        "x-decomp-pca-csr": "no reference"}
