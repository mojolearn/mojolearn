#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The `classical2` family of tools/bench_board.py: the wheel's remaining
classical estimators against scikit-learn, umap-learn, statsmodels, FAISS,
cuML and cuVS on the same box, interleaved round by round, quality beside
every time.

    python3 tools/bench_board_more.py prep --data DIR --lanes umap,gmm --datasets taxi
    python3 tools/bench_board_more.py race --lane umap --dataset taxi --data DIR \\
        --arms ours,ours-fast,umap-learn-cpu --rounds 5 --out DIR --work DIR \\
        --ours-python PY --theirs-python PY

It speaks tools/classical_two_datasets.py's protocol and reuses its `Worker`
and its block helpers (stride sampling, the Istella sentinel clean, the fit
rows' standardization): one persistent worker process per arm, one warm-up
round then `--rounds` timed rounds, the arm order rotated every round, and
one race JSON whose shape tools/bench_board.py's `classical_cells` reads.

THE ARMS
--------
  ours          the wheel's public estimator, MOJOLEARN_NUMERIC_MODE=identical,
                read back from the binary it holds (`numeric_mode_used()`, or
                the lane's binding's `<prefix>_numeric_mode()` for the classes
                without the mixin). The input is a host float32 array and the
                upload is inside the clock.
  ours-fast     the same estimator under MOJOLEARN_NUMERIC_MODE=fast (Apple);
                a readback other than `fast` refuses the arm by name.
  sklearn-cpu   scikit-learn on every core as installed (no thread caps,
                n_jobs=-1 where the estimator takes one).
  umap-learn-cpu           umap-learn with random_state=7: umap-learn itself
                           then runs ONE thread (its rule for a seeded fit).
  umap-learn-cpu-unseeded  umap-learn with random_state=None and n_jobs=-1,
                           every core; the one setting that differs is named.
  statsmodels-cpu  statsmodels, one fit per series, the series spread over
                every core with joblib (loky, n_jobs=-1).
  faiss-cpu     faiss IndexIVFFlat on every OpenMP thread.
  cuml-gpu      RAPIDS cuML, inputs uploaded to the device before the clock
                (their fast arm, as tools/classical_two_datasets.py does).
  cuvs-gpu      cuVS ivf_flat from the pinned rapids set, the same way.

Every lane's settings, and every mismatch that cannot be avoided with its
one-line reason, are in LANE_CONFIG below; tools/bench_board.py copies them
into every cell's `settings`.

THE DATA (prep, untimed, once per box and row cap)
--------------------------------------------------
taxi and Istella-S through tools/speed_gbdt_arm.py's loaders (the trees
harness's caches, staged from R2; nothing is downloaded), the Istella
missing sentinel cleaned to 0.0, stride samples of the train and test
splits. Supervised and kernel blocks are STANDARDIZED by the fit rows (a
Gaussian kernel or a penalized linear model on raw Istella columns spanning
seven orders of magnitude is not a problem any user fits). The blocks:

    manifold  X 20,000 stride rows                       umap, spectral-embedding
    cls       X 1,000,000 + Xq 100,000, y binary          logreg, linearsvc, knn-clf,
                                                          spectral, agglomerative, gpc
    reg       X 1,000,000 + Xq 100,000, y real            ridge, lasso, elasticnet,
                                                          linearsvr, knn-reg, gmm, gpr,
                                                          svr, kernel-ridge, nystroem,
                                                          rbf-sampler
    tsvd      X 1,000,000 raw (sentinel cleaned only)     tsvd
    ivf       tools/knn_datasets.real_block (the knn lane's block, raw)   ivf
    arma      64 synthetic ARMA(1,1) series, 2,100 points (seed 7)        arima
    seasonal  64 synthetic hourly series, period 24, 1,488 points (seed 7) ets

Lanes that are O(n^2) or O(n^3) take a DOCUMENTED stride subset of their
block, the SAME rows for every arm (`lane_arrays`): knn-* 200,000 fit rows
and 4,000 queries; spectral and agglomerative 10,000 rows; gmm 100,000 fit
rows and 20,000 held-out rows; gpr and gpc 3,000 fit and 3,000 held-out rows;
svr and kernel-ridge 10,000 and 10,000; nystroem and rbf-sampler 100,000 rows
transformed, the kernel check on 1,000 of them.

THE TIME SERIES ARE SYNTHETIC. The repo's own ARIMA quality work
(bench/results/fast_quality_audit_2026-09-26/arima_quality.py) fits seeded
synthetic ARMA series, and no ARIMA or Holt-Winters bench reads taxi or
Istella, so these two lanes do the same: `arma` is 64 ARMA(1,1) series (phi
0.6, theta 0.3, 200 burn-in points dropped) and `seasonal` is 64 series of
level + trend + a period-24 sine + noise, every one from default_rng(7). The
last 100 (arma) and 48 (seasonal) points of each series are held out for
the forecast error.

QUALITY (the conductor, float64 NumPy, from each arm's saved outputs; never
the libraries' own scorers)
-------------------------------------------------------------------------
  umap, spectral-embedding  trustworthiness at k = 15 over every embedded row
                (sklearn.manifold.trustworthiness's formula, computed in row
                chunks so 20,000 rows fit in memory; equal to scikit-learn's
                on small data in tools/test_bench_board_more.py)
  gmm           held-out mean log-likelihood and BIC on the fit rows, both
                from each arm's weights, means and covariances
  logreg, gpc   held-out accuracy and log loss
  linearsvc, knn-clf  held-out accuracy
  ridge, lasso, elasticnet, linearsvr, knn-reg, svr, kernel-ridge
                held-out R2 and RMSE
  gpr           held-out RMSE, R2 and mean log predictive density
  tsvd          explained-variance ratio sum (scikit-learn's TruncatedSVD
                definition) and relative reconstruction error
  spectral, agglomerative  cluster count, silhouette on every clustered row,
                ARI against ours
  nystroem, rbf-sampler  relative Frobenius error of Z Z^T against the exact
                RBF kernel on the check rows
  arima         mean log-likelihood, mean AIC (2N - 2 llf with the same N on
                every arm), forecast RMSE over the held-out points, in-sample
                one-step RMSE
  ets           forecast RMSE over the held-out points, in-sample one-step RMSE
                (times t >= 2 * period, where every arm has a prediction)
  ivf           recall@10 against a float64 NumPy brute force (the classical
                knn lane's function)
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

SEED = 7
FAMILY = "classical2"

# ---------------------------------------------------------------------------
# Shapes (the full board). `--max-rows` caps every row count for a smoke.
# ---------------------------------------------------------------------------
MANIFOLD_ROWS = 20_000
LIN_ROWS = 1_000_000
EVAL_ROWS = 100_000
TSVD_ROWS = 1_000_000
KNN_FIT = 200_000
KNN_QUERIES = 4_000
CLUSTER_ROWS = 10_000
GMM_FIT = 100_000
GMM_EVAL = 20_000
GP_FIT = 3_000
GP_EVAL = 3_000
#: The GP ridge: the value the IDENTICAL profile pins (mojolearn.identical.gp.fp32.v1
#: refuses any other alpha), used on every arm.
GP_ALPHA = 2.0 ** -20
#: The regressor's observation noise, carried by a WhiteKernel on every arm.
GP_NOISE = 1e-2
KERNEL_FIT = 10_000
KERNEL_EVAL = 10_000
KAPPROX_ROWS = 100_000
KAPPROX_CHECK = 1_000
KAPPROX_COMPONENTS = 256
IVF_INDEX = 400_000
IVF_QUERIES = 4_000
TS_SERIES = 64
ARMA_FIT, ARMA_H = 2_000, 100
SEASON_PERIOD = 24
SEASON_FIT, SEASON_H = SEASON_PERIOD * 60, 48

K_TRUST = 15
N_CLUSTERS = 8
KNN_K = 10
#: cuML benchmark tSVD shared_args n_components=10 (tools/bench_board_harness.py)
TSVD_COMPONENTS = 10
#: cuML benchmark SpectralClustering shared_args: n_init=1, random_state=42
#: (the board's seed for this lane, bench_board_params.LANE_SEED)
SPECTRAL_N_INIT = 1
SPECTRAL_SEED = 42
#: FAIRNESS FIX (2026-10-13 audit): one eigensolver tolerance on every spectral arm. It was each
#: library's default: ours' Lanczos stops at 1e-5, scikit-learn's ARPACK at eigen_tol='auto' (0,
#: machine precision), so the arms stopped at different accuracies. 1e-5 (ours' and cuVS's
#: default) is now passed to ours, scikit-learn and cuML (where its build takes it). Each
#: library applies it through its own convergence test (ARPACK's Ritz-value accuracy, ours'
#: Lanczos residual), named in the lane's mismatches. Results raced before this change were
#: wrong for these lanes; apply extra scrutiny.
SPECTRAL_EIGEN_TOL = 1e-5
#: cuML benchmark ElasticNet shared_args alpha=0.1, l1_ratio=0.5
ENET_ALPHA = 0.1
#: cuML benchmark UMAP shared_args n_neighbors=5, n_epochs=500
UMAP_NEIGHBORS = 5
UMAP_EPOCHS = 500
GMM_COMPONENTS = 8
IVF_NLIST, IVF_NPROBE, IVF_K = 1024, 32, 10


def _ours_ivf_train_rows(n, nlist):
    """How many rows OUR IVFIndex trains its coarse k-means on (IDENTICAL):
    every s-th row, s = ivf_trainset_stride(n, n_lists)
    (ivf/impl/neighbors/ivf_flat/ivf_flat_index.mojo, IVF_TRAINSET_STRIDE,
    in ours since 3c76388c9, 2026-10-08), transcribed in integers (the same
    function as tools/bench_board_algos.py's).

    FAIRNESS FIX (2026-10-13 audit): each library trained its quantizer on its
    own default sample (FAISS 256 rows per list = 262,144 rows, cuVS
    kmeans_trainset_fraction 0.5 by default). Both opponents are now given this
    count explicitly. Results raced before this change were wrong for this
    lane; apply extra scrutiny."""
    if n <= 1 or nlist < 1:
        return n
    target = min(n // 2, 256 * nlist)          # IVF_TRAIN_ROWS_PER_LIST
    target = max(target, min(n, 39 * nlist), nlist)   # IVF_TRAIN_MIN_ROWS_PER_LIST
    return n // max(1, n // target)
ARIMA_ORDER = (1, 0, 1)
ARIMA_SEASONAL = (0, 0, 0, 0)
#: Holt-Winters convergence tolerance: ours' and cuML's parameter (their
#: default, set explicitly); statsmodels has none.
ETS_EPS = 2.24e-3
#: The SVR kernel cache on every arm that takes one (scikit-learn's value
#: here since the lane began; ours honors it at predict only, DEVIATION 871).
SVR_CACHE_MB = 2000.0

#: lane -> (block, the binding its estimator answers from, datasets)
LANES = {
    "umap": ("manifold", "_mojolearn_umap", ("taxi", "istella")),
    "spectral-embedding": ("manifold", "_mojolearn_spectral", ("taxi", "istella")),
    "gmm": ("reg", "_mojolearn_mixture", ("taxi", "istella")),
    "logreg": ("cls", "_mojolearn_estimators", ("taxi", "istella")),
    "linearsvc": ("cls", "_mojolearn_estimators", ("taxi", "istella")),
    "ridge": ("reg", "_mojolearn_estimators", ("taxi", "istella")),
    "lasso": ("reg", "_mojolearn_solver", ("taxi", "istella")),
    "elasticnet": ("reg", "_mojolearn_solver", ("taxi", "istella")),
    "linearsvr": ("reg", "_mojolearn_estimators", ("taxi", "istella")),
    "tsvd": ("tsvd", "_mojolearn_estimators", ("taxi", "istella")),
    "knn-clf": ("cls", "_mojolearn", ("taxi", "istella")),
    "knn-reg": ("reg", "_mojolearn", ("taxi", "istella")),
    "spectral": ("cls", "_mojolearn_spectral", ("taxi", "istella")),
    "agglomerative": ("cls", "_mojolearn_estimators", ("taxi", "istella")),
    "gpr": ("reg", "_mojolearn_gp", ("taxi", "istella")),
    "gpc": ("cls", "_mojolearn_gp", ("taxi", "istella")),
    "svr": ("reg", "_mojolearn_svm", ("taxi", "istella")),
    "kernel-ridge": ("reg", "_mojolearn_kernel_methods", ("taxi", "istella")),
    "nystroem": ("reg", "_mojolearn_kernel_methods", ("taxi", "istella")),
    "rbf-sampler": ("reg", "_mojolearn_kernel_methods", ("taxi", "istella")),
    "arima": ("arma", "_mojolearn_arima", ("synthetic",)),
    "ets": ("seasonal", "_mojolearn_tsa", ("synthetic",)),
    "ivf": ("ivf", "_mojolearn_ivf", ("taxi", "istella")),
}
LANE_ORDER = tuple(LANES)

#: The bindings the 0.8.22 wheel ships a FAST tier for
#: (mojolearn._backend._CLASSICAL_FAST, read from the wheel). Every lane above
#: answers from one of them, so every lane races FAST beside IDENTICAL on
#: Apple; an `ours-fast` worker whose readback is not `fast` refuses by name.
FAST_BINDINGS = frozenset({
    "_mojolearn", "_mojolearn_estimators", "_mojolearn_svm", "_mojolearn_solver",
    "_mojolearn_metrics", "_mojolearn_preprocessing", "_mojolearn_tsa",
    "_mojolearn_linalg", "_mojolearn_arima", "_mojolearn_gp",
    "_mojolearn_kernel_methods", "_mojolearn_mixture", "_mojolearn_hdbscan",
    "_mojolearn_resample", "_mojolearn_ivf",
    # lane binding-split-3: the spectral and UMAP entries left the metrics binding.
    "_mojolearn_spectral", "_mojolearn_umap"})


def has_fast(lane):
    return LANES[lane][1] in FAST_BINDINGS


def block_of(lane):
    return LANES[lane][0]


def datasets_of(lane):
    return LANES[lane][2]


#: FAIRNESS FIX (2026-10-13 audit): cuML arms that run a different algorithm from ours raced
#: as if comparable. Ridge: ours' IDENTICAL default solves the centered Gram by Cholesky
#: (glm/impl/gram_solve.mojo, MOJOLEARN_CLASSICAL_LINEAR_GRAM_SOLVE, the eigen route only when
#: its trust gate rejects the factor) although it is constructed solver='eig'; cuML has no
#: Cholesky solver and its 'eig' also forms U = A V. Lasso / ElasticNet: the race declared
#: precompute=False, but ours' coordinate descent forms X^T X once and sweeps the Gram
#: (solver/impl/cd.mojo CD_IDN_GRAM / CD_FAST_GRAM, shape rule solver/impl/cd_gram_rule.mojo),
#: while cuML's cd sweeps every row per coordinate and refuses precompute (UnsupportedOnGPU).
#: These arms now refuse by name (build() raises); scikit-learn, whose public API has the
#: matching solver (Ridge 'cholesky', Lasso/ElasticNet precompute=True), is the arm instead.
#: Results raced before this change were wrong for these lanes; apply extra scrutiny.
REFUSED = {
    ("ridge", "cuml-gpu"): "different algorithm: ours solves the centered normal equations by "
                           "Cholesky (eigendecomposition only when its trust gate rejects the "
                           "factor); cuML Ridge has no Cholesky solver ('eig' also forms U = A V)",
    ("lasso", "cuml-gpu"): "different algorithm: ours' coordinate descent forms X^T X once and "
                           "sweeps the Gram; cuML's cd sweeps every row per coordinate and "
                           "refuses precompute (UnsupportedOnGPU)",
    ("elasticnet", "cuml-gpu"): "different algorithm: ours' coordinate descent forms X^T X once "
                                "and sweeps the Gram; cuML's cd sweeps every row per coordinate "
                                "and refuses precompute (UnsupportedOnGPU)",
    # FAIRNESS FIX (2026-10-13 audit): scikit-learn's LinearSVC / LinearSVR are liblinear
    # (dual coordinate descent, or for LinearSVC a primal trust-region Newton) with a penalized
    # intercept (intercept_scaling), while ours and cuML run L-BFGS on the primal with an
    # unpenalized intercept: a different algorithm and a different model. No CPU library has
    # ours' formulation, so on Apple and AMD these lanes have no opponent; cuML stays on NVIDIA.
    # Results raced before this change were wrong for these lanes; apply extra scrutiny.
    ("linearsvc", "sklearn-cpu"): "different algorithm and model: liblinear (dual='auto' takes "
                                  "its primal trust-region Newton here) with a penalized "
                                  "intercept; ours and cuML L-BFGS on the primal with an "
                                  "unpenalized intercept",
    ("linearsvr", "sklearn-cpu"): "different algorithm and model: liblinear dual coordinate "
                                  "descent with a penalized intercept; ours and cuML L-BFGS on "
                                  "the primal with an unpenalized intercept",
    # FAIRNESS FIX (2026-10-13 audit): tsvd raced ours' algorithm='covariance_eigh' (one Gram
    # matrix X^T X, then its eigendecomposition) against scikit-learn's 'arpack' (Lanczos
    # iterations of matrix-vector products over X): a declared but different algorithm.
    # scikit-learn's TruncatedSVD has only 'arpack' and 'randomized', and no CPU library has a
    # Gram-eigh TSVD, so on Apple and AMD tsvd has no opponent; cuML (algorithm='full', the
    # eigendecomposition of X^T X, ours' algorithm) stays on NVIDIA. A like-for-like CPU race
    # would be ours algorithm='randomized' against scikit-learn 'randomized' (a separate lane).
    # Results raced before this change were wrong for this lane; apply extra scrutiny.
    ("tsvd", "sklearn-cpu"): "different algorithm: ours 'covariance_eigh' (the eigendecomposition "
                             "of X^T X); scikit-learn TruncatedSVD has only 'arpack' (Lanczos on "
                             "X) and 'randomized', and no CPU library has ours' algorithm",
}

#: Opponent arms per vendor and lane. Apple and AMD: the CPU libraries on every
#: core (none of them has an Apple or AMD GPU path). NVIDIA: cuML or cuVS where
#: they carry the algorithm, scikit-learn or statsmodels on the CPU where they
#: do not (NOT_PLANNED says which and why).
_CPU = {
    "umap": ("umap-learn-cpu", "umap-learn-cpu-unseeded"),
    "arima": ("statsmodels-cpu",), "ets": ("statsmodels-cpu",),
    "ivf": ("faiss-cpu",),
}
OPPONENTS = {
    "apple": {lane: _CPU.get(lane, ("sklearn-cpu",)) for lane in LANE_ORDER},
    # FAIRNESS FIX (2026-10-13 audit): AMD's IVF-Flat opponent is hipVS on the GPU (AMD's cuVS
    # port), not faiss on the CPU; the board races the GPU opponent when one exists. Results raced
    # before this change were wrong for this lane; apply extra scrutiny.
    "amd": dict({lane: _CPU.get(lane, ("sklearn-cpu",)) for lane in LANE_ORDER},
                ivf=("faiss-cpu", "hipvs-gpu")),
    "nvidia": {
        "umap": ("cuml-gpu",),
        "spectral-embedding": ("cuml-gpu", "sklearn-cpu"),
        "gmm": ("sklearn-cpu",),
        # FAIRNESS FIX (2026-10-13 audit): ridge, lasso and elasticnet race scikit-learn's
        # matching solver here; their cuML arms are REFUSED (above)
        "logreg": ("cuml-gpu",), "linearsvc": ("cuml-gpu",), "ridge": ("sklearn-cpu",),
        "lasso": ("sklearn-cpu",), "elasticnet": ("sklearn-cpu",), "linearsvr": ("cuml-gpu",),
        "tsvd": ("cuml-gpu",), "knn-clf": ("cuml-gpu",), "knn-reg": ("cuml-gpu",),
        "spectral": ("cuml-gpu", "sklearn-cpu"),
        "agglomerative": ("cuml-gpu",),
        "gpr": ("sklearn-cpu",), "gpc": ("sklearn-cpu",),
        "svr": ("cuml-gpu",), "kernel-ridge": ("cuml-gpu",),
        "nystroem": ("sklearn-cpu",), "rbf-sampler": ("sklearn-cpu",),
        "arima": ("cuml-gpu", "statsmodels-cpu"), "ets": ("cuml-gpu", "statsmodels-cpu"),
        "ivf": ("cuvs-gpu",),
    },
}
# FAIRNESS FIX (2026-10-13 audit): a REFUSED (lane, arm) never stands in a roster, on any vendor.
for _v in OPPONENTS:
    for _lane in list(OPPONENTS[_v]):
        OPPONENTS[_v][_lane] = tuple(a for a in OPPONENTS[_v][_lane] if (_lane, a) not in REFUSED)

#: Opponents that are NOT on the board, by name, with the reason. The board
#: prints this list; nothing is dropped silently.
NOT_PLANNED = {
    "apple": [
        "cuML and cuVS: CUDA only; no Apple build exists.",
        "faiss-gpu: CUDA only; faiss-cpu is the arm on this box.",
    ] + ["scikit-learn on %s: refused, %s (2026-10-13 audit); no opponent on this box."
         % (_lane, _why) for (_lane, _arm), _why in sorted(REFUSED.items()) if _arm == "sklearn-cpu"],
    "amd": [
        "cuML: CUDA only; no ROCm build exists. cuVS's ROCm port, hipVS (amd-hipvs), is the "
        "IVF-Flat GPU arm (hipvs-gpu); it has no ivf_sq, refine, UMAP, spectral or k-NN "
        "estimators, so those lanes keep their CPU opponents.",
        "faiss-gpu: the pinned FAISS GPU builds are CUDA; faiss-cpu is the arm on this box.",
    ] + ["scikit-learn on %s: refused, %s (2026-10-13 audit); no opponent on this box."
         % (_lane, _why) for (_lane, _arm), _why in sorted(REFUSED.items()) if _arm == "sklearn-cpu"],
    "nvidia": [
        "cuML GaussianMixture, GaussianProcessRegressor/Classifier, Nystroem, RBFSampler: "
        "cuML 26.8.0 has none; scikit-learn on the CPU is the arm.",
        "faiss-gpu: no pinned PyPI wheel for this image; cuVS ivf_flat from the pinned "
        "rapids set (cuvs-cu12==26.8.1) is the IVF-Flat GPU arm.",
        "umap-learn and faiss-cpu: not installed on NVIDIA; cuML UMAP and cuVS are the arms.",
        "cuML SpectralClustering/SpectralEmbedding: present only in newer cuML; if the "
        "pinned 26.8.0 lacks them the arm refuses by name and scikit-learn stands beside it.",
    ] + ["cuML on %s: refused, %s (2026-10-13 audit); scikit-learn on the CPU is the arm."
         % (_lane, _why) for (_lane, _arm), _why in sorted(REFUSED.items())],
}

#: What every arm of a lane is set to, and every mismatch that could not be
#: avoided (one line each). tools/bench_board.py copies this into each cell.
_STD = "standardized by the fit rows"
LANE_CONFIG = {
    "umap": {
        "rows": "%d stride rows of the train split, %s" % (MANIFOLD_ROWS, _STD),
        "params": "n_neighbors=5, n_epochs=500 (the cuML benchmark's UMAP), n_components=2, "
                  "min_dist=0.1, spread=1.0, "
                  "metric='euclidean', init='spectral', learning_rate=1.0, repulsion_strength=1.0, "
                  "negative_sample_rate=5, set_op_mix_ratio=1.0, local_connectivity=1.0, random_state=7",
        "timed": "fit (ours fit_transform) from host rows to the embedding",
        "quality": "trustworthiness k=15 over every row (sklearn's formula, chunked)",
        "mismatches": [
            "neighbors: exact on every arm: ours brute force; cuML build_algo='brute_force_knn'; "
            "umap-learn the exact k-NN of scikit-learn's brute NearestNeighbors inside its clock, "
            "passed as precomputed_knn (FAIRNESS FIX 2026-10-13: it was NN-descent, approximate)",
            "umap-learn-cpu: random_state=7 makes umap-learn run one thread (its rule)",
            "umap-learn-cpu-unseeded: random_state=None and n_jobs=-1, the every-core setting; "
            "the seed is the one parameter that differs",
            "spectral init: each library's own eigensolver and tolerance (ours: Lanczos, at most "
            "20 basis vectors)",
        ],
    },
    "spectral-embedding": {
        "rows": "the umap block (%d stride rows, %s)" % (MANIFOLD_ROWS, _STD),
        "params": "n_components=2, affinity='nearest_neighbors', n_neighbors=10, random_state=7",
        "timed": "fit_transform",
        "quality": "trustworthiness k=15 over every row",
        "mismatches": ["eigensolver: ours Lanczos, scikit-learn ARPACK, cuML its own; "
                       "eigen_tol=1e-5 passed to every arm (FAIRNESS FIX 2026-10-13: it was each "
                       "library's default, scikit-learn's 'auto' = machine precision), applied "
                       "through each library's own convergence test"],
    },
    "gmm": {
        "rows": ("%d fit and %d held-out stride rows of the reg block (%s); "
                 "an explicitly full_dataset_coverage recipe retains all fit/eval rows")
                % (GMM_FIT, GMM_EVAL, _STD),
        "opponent_precision": "float32 on every arm (FAIRNESS FIX 2026-10-13: scikit-learn was promoted to float64 inside its clock); a float32 covariance failure refuses the arm by name",
        "params": "n_components=8, covariance_type='full', tol=1e-3, reg_covar=1e-6 on taxi and "
                  "3e-3 on Istella-S (GMM_REG_COVAR), max_iter=100, "
                  "init_params='kmeans', n_init=1, warm_start=False, random_state=7",
        "timed": "fit",
        "quality": "held-out mean log-likelihood, BIC on the fit rows (from each arm's parameters)",
        "mismatches": ["init_params='kmeans': each library seeds its own k-means (ours the "
                       "identity-certified k-means, scikit-learn KMeans(n_init=1, k-means++))"],
        "reg_covar": "Istella-S takes 3e-3 on every arm: on its 100,000 x 200 float32 fit rows "
                     "scikit-learn's GaussianMixture refuses at 1e-3 (ill-defined empirical "
                     "covariance) and both arms fit at 3e-3 (m2pro, 2026-09-29, "
                     "tools/gmm_istella_probe.py); taxi keeps 1e-6, where both arms fit",
        "data": "constant columns dropped: the columns constant on the fit rows (Istella-S: 20 of 220 on the 100,000 fit rows) are removed from X and Xq before the clock, the same for every arm; a full covariance over them is singular, and on the raw float32 rows ours, scikit-learn float32 and both Bayesian mixtures refused (ill-defined empirical covariance) where only scikit-learn float64 fitted (m3ultra-b, 2026-09-29, tools/gmm_istella_probe.py)",
    },
    "logreg": {
        "rows": "%d fit and %d held-out stride rows (%s)" % (LIN_ROWS, EVAL_ROWS, _STD),
        "params": "penalty='l2', C=1.0, tol=1e-4, max_iter=1000, fit_intercept=True, "
                  "class_weight=None; ours and cuML linesearch_max_iter=50, L-BFGS memory 5 "
                  "(cuML lbfgs_memory=5; ours fixes 5); "
                  "scikit-learn random_state=7",
        "timed": "fit",
        "quality": "held-out accuracy and log loss",
        "mismatches": ["solver: ours 'qn' (L-BFGS, cuML's), scikit-learn 'lbfgs', cuML 'qn'; "
                       "each library's own stopping rule reads tol",
                       "seed: ours and cuML LogisticRegression have no seed argument",
                       "l1_ratio: ours None, scikit-learn None or 0.0 (its l2 spelling from 1.8)"],
    },
    "linearsvc": {
        "rows": "%d fit and %d held-out stride rows (%s)" % (LIN_ROWS, EVAL_ROWS, _STD),
        "params": "penalty='l2', loss='squared_hinge', C=1.0, tol=1e-4, max_iter=1000, fit_intercept=True, "
                  "class_weight=None; ours and cuML penalized_intercept=False; scikit-learn "
                  "intercept_scaling=1.0, random_state=7",
        "timed": "fit",
        "quality": "held-out accuracy",
        "mismatches": ["solver: ours and cuML L-BFGS on the primal with an unpenalized intercept; "
                       "scikit-learn liblinear (dual='auto'), which penalizes the intercept",
                       "seed: ours and cuML LinearSVC have no seed argument"],
    },
    # FAIRNESS FIX (2026-10-13 audit): the note said ours ran 'eig' like cuML; ours' IDENTICAL
    # default is the Cholesky of the centered Gram. Results raced before this change were wrong
    # for this lane; apply extra scrutiny.
    "ridge": {
        "rows": "%d fit and %d held-out stride rows (%s)" % (LIN_ROWS, EVAL_ROWS, _STD),
        "params": "alpha=1.0, fit_intercept=True; scikit-learn positive=False, random_state=7",
        "timed": "fit", "quality": "held-out R2 and RMSE",
        "mismatches": ["solver: ours is constructed solver='eig' (the only name it takes besides "
                       "'auto'), but its IDENTICAL fit solves the centered normal equations "
                       "(X - mu)^T (X - mu) + alpha I by Cholesky (glm/impl/gram_solve.mojo), "
                       "falling back to the eigendecomposition only when its trust gate rejects "
                       "the factor; its FAST fit (Apple) is the eigendecomposition. scikit-learn "
                       "solver='cholesky' is the same algorithm. cuML is refused: it has no "
                       "Cholesky solver and its 'eig' also forms U = A V",
                       "seed: ours Ridge has no seed argument"],
    },
    # FAIRNESS FIX (2026-10-13 audit): the lasso / elasticnet notes declared precompute=False on
    # every arm, but ours' coordinate descent forms X^T X once and sweeps the Gram. scikit-learn
    # now races precompute=True (its Gram coordinate descent) and cuML is refused. Results raced
    # before this change were wrong for these lanes; apply extra scrutiny.
    "lasso": {
        "rows": "%d fit and %d held-out stride rows (%s)" % (LIN_ROWS, EVAL_ROWS, _STD),
        "params": "alpha=0.01, fit_intercept=True, max_iter=1000, tol=1e-4, selection='cyclic', "
                  "positive=False; ours solver='cd' and precompute=False (the only value it "
                  "takes), scikit-learn precompute=True",
        "timed": "fit", "quality": "held-out R2 and RMSE",
        "mismatches": ["precompute: ours is constructed precompute=False but its coordinate "
                       "descent (IDENTICAL and FAST) forms X^T X and X^T y once and sweeps the "
                       "Gram whenever solver/impl/cd_gram_rule.mojo's shape rule holds (tall, "
                       "at most 256 columns: both datasets here); scikit-learn precompute=True "
                       "is that algorithm. cuML is refused: its cd sweeps every row per "
                       "coordinate and refuses precompute",
                       "seed: ours refuses random_state (it selects nothing with "
                       "selection='cyclic'); scikit-learn random_state=7",
                       "tol: each library's own stopping rule reads it"],
    },
    "elasticnet": {
        "rows": "%d fit and %d held-out stride rows (%s)" % (LIN_ROWS, EVAL_ROWS, _STD),
        "params": "alpha=0.1, l1_ratio=0.5 (the cuML benchmark's ElasticNet), fit_intercept=True, "
                  "max_iter=1000, tol=1e-4, selection='cyclic', positive=False; ours "
                  "solver='cd' and precompute=False (the only value it takes), scikit-learn "
                  "precompute=True",
        "timed": "fit", "quality": "held-out R2 and RMSE",
        "mismatches": ["precompute: ours is constructed precompute=False but its coordinate "
                       "descent (IDENTICAL and FAST) forms X^T X and X^T y once and sweeps the "
                       "Gram whenever solver/impl/cd_gram_rule.mojo's shape rule holds (tall, "
                       "at most 256 columns: both datasets here); scikit-learn precompute=True "
                       "is that algorithm. cuML is refused: its cd sweeps every row per "
                       "coordinate and refuses precompute",
                       "seed: ours refuses random_state (it selects nothing with "
                       "selection='cyclic'); scikit-learn random_state=7",
                       "tol: each library's own stopping rule reads it"],
    },
    "linearsvr": {
        "rows": "%d fit and %d held-out stride rows (%s)" % (LIN_ROWS, EVAL_ROWS, _STD),
        "params": "penalty='l2', loss='epsilon_insensitive', epsilon=0.0, C=1.0, tol=1e-4, "
                  "max_iter=1000, fit_intercept=True",
        "timed": "fit", "quality": "held-out R2 and RMSE",
        "mismatches": ["penalty='l2' set on ours and cuML (their default is 'l1'); scikit-learn "
                       "has only l2", "solver: ours and cuML L-BFGS on the primal; scikit-learn "
                       "liblinear dual coordinate descent (dual=True, the only form for this loss)",
                       "intercept: ours and cuML penalized_intercept=False; scikit-learn "
                       "intercept_scaling=1.0 (liblinear penalizes it)",
                       "seed: ours and cuML LinearSVR have no seed argument; scikit-learn 7"],
    },
    "tsvd": {
        "rows": "%d stride rows of the train split, raw (sentinel cleaned, not scaled)" % TSVD_ROWS,
        "params": "n_components=10 (the cuML benchmark's tSVD), tol=0.0, n_iter=5, "
                  "n_oversamples=10, random_state=7",
        "timed": "fit",
        "quality": "explained-variance ratio sum (TruncatedSVD's definition), relative "
                   "reconstruction error",
        "mismatches": ["algorithm: ours 'covariance_eigh' (eigh of X^T X), scikit-learn "
                       "'arpack' (tol=0, exact to ARPACK's tolerance), cuML 'full'"],
    },
    "knn-clf": {
        "rows": "%d fit rows, %d queries (stride subsets of the cls block, %s)" % (KNN_FIT, KNN_QUERIES, _STD),
        "params": "n_neighbors=10, weights='uniform', metric='euclidean', algorithm='brute'",
        "timed": "fit + predict of the queries", "quality": "held-out accuracy",
        "mismatches": ["seed: no arm has a seed argument (exact search)"],
    },
    "knn-reg": {
        "rows": "%d fit rows, %d queries (stride subsets of the reg block, %s)" % (KNN_FIT, KNN_QUERIES, _STD),
        "params": "n_neighbors=10, weights='uniform', metric='euclidean', algorithm='brute'",
        "timed": "fit + predict of the queries", "quality": "held-out R2 and RMSE",
        "mismatches": ["seed: no arm has a seed argument (exact search)"],
    },
    "spectral": {
        "rows": "%d stride rows of the cls block (%s); O(n^2) affinity" % (CLUSTER_ROWS, _STD),
        "params": "n_clusters=8, affinity='nearest_neighbors', n_neighbors=10, n_init=1, "
                  "random_state=42 (the cuML benchmark's SpectralClustering), "
                  "assign_labels='kmeans', n_components=8",
        "timed": "fit", "quality": "cluster count, silhouette, ARI vs ours",
        "mismatches": ["eigensolver: ours Lanczos, scikit-learn ARPACK, eigen_tol=1e-5 on every "
                       "arm (FAIRNESS FIX 2026-10-13: scikit-learn's 'auto' was machine precision), "
                       "each through its own convergence test; each library's own k-means on the "
                       "embedding",
                       "gamma, degree, coef0: not read by the nearest_neighbors affinity; ours "
                       "refuses any value (None), scikit-learn holds 1.0, 3, 1"],
    },
    "agglomerative": {
        "rows": "%d stride rows of the cls block (%s); O(n^2)" % (CLUSTER_ROWS, _STD),
        "params": "n_clusters=8, linkage='single', metric='euclidean' (ours and cuML "
                  "connectivity='pairwise')",
        "timed": "fit", "quality": "cluster count, silhouette, ARI vs ours",
        "mismatches": ["single linkage only: ours and cuML implement no other linkage",
                       "seed: no arm has a seed argument (deterministic)"],
    },
    "gpr": {
        "rows": "%d fit and %d held-out stride rows of the reg block (%s); O(n^3)" % (GP_FIT, GP_EVAL, _STD),
        "params": "kernel=ConstantKernel(1.0) * RBF(length_scale=sqrt(d)) + WhiteKernel(noise_level=%g), "
                  "alpha=2**-20 (the one ridge IDENTICAL accepts beside 0; the noise lives in the "
                  "WhiteKernel so the float32 factor of K exists on taxi's near-duplicate rows), "
                  "optimizer=None, normalize_y=False, n_restarts_optimizer=0, random_state=7" % 1e-2,
        "timed": "fit",
        "quality": "held-out RMSE, R2, mean log predictive density (variance std^2 + alpha)",
        "mismatches": ["kernel: the same kernel built from each library's own classes"],
    },
    "gpc": {
        "rows": "%d fit and %d held-out stride rows of the cls block (%s); O(n^3)" % (GP_FIT, GP_EVAL, _STD),
        "params": "kernel=ConstantKernel(1.0) * RBF(length_scale=sqrt(d)), optimizer=None, "
                  "max_iter_predict=100, n_restarts_optimizer=0",
        "timed": "fit", "quality": "held-out accuracy and log loss",
        "mismatches": ["seed: ours refuses random_state (optimizer=None draws nothing); "
                       "scikit-learn random_state=7"],
    },
    "svr": {
        "rows": "%d fit and %d held-out stride rows of the reg block (%s)" % (KERNEL_FIT, KERNEL_EVAL, _STD),
        "params": "kernel='rbf', gamma=1/d, C=1.0, epsilon=0.1, tol=1e-3, degree=3, coef0=0.0, "
                  "max_iter=-1, cache_size=2000 MB",
        "timed": "fit", "quality": "held-out R2 and RMSE",
        "mismatches": ["cache_size=2000 on every arm; ours honors it at predict only (DEVIATION "
                       "871); libsvm is single-threaded; shrinking=True is scikit-learn's only",
                       "seed: no arm has a seed argument"],
    },
    "kernel-ridge": {
        "rows": "%d fit and %d held-out stride rows of the reg block (%s)" % (KERNEL_FIT, KERNEL_EVAL, _STD),
        "params": "alpha=1.0, kernel='rbf', gamma=1/d, degree=3, coef0=1.0",
        "timed": "fit", "quality": "held-out R2 and RMSE",
        "mismatches": ["seed: no arm has a seed argument (closed-form fit)"],
    },
    "nystroem": {
        "rows": "%d stride rows of the reg block (%s); kernel check on the first %d" % (
            KAPPROX_ROWS, _STD, KAPPROX_CHECK),
        "params": "kernel='rbf', gamma=1/d, n_components=%d, random_state=7" % KAPPROX_COMPONENTS,
        "timed": "fit_transform of every row",
        "quality": "relative Frobenius error of Z Z^T against the exact kernel on the check rows",
        "mismatches": ["the landmark rows are each library's own random draw from seed 7",
                       "degree=3, coef0=1.0 on every arm; the rbf kernel reads neither"],
    },
    "rbf-sampler": {
        "rows": "%d stride rows of the reg block (%s); kernel check on the first %d" % (
            KAPPROX_ROWS, _STD, KAPPROX_CHECK),
        "params": "gamma=1/d, n_components=%d, random_state=7" % KAPPROX_COMPONENTS,
        "timed": "fit_transform of every row",
        "quality": "relative Frobenius error of Z Z^T against the exact kernel on the check rows",
        "mismatches": ["the random Fourier features are each library's own draw from seed 7"],
    },
    "arima": {
        "rows": "%d synthetic ARMA(1,1) series, %d fit points, %d held out" % (TS_SERIES, ARMA_FIT, ARMA_H),
        "params": "order=(1,0,1), seasonal_order=(0,0,0,0), trend='c' (cuML fit_intercept=True), "
                  "maxiter=1000, maximum likelihood",
        "timed": "fit of every series",
        "quality": "mean llf, mean AIC (2N - 2 llf, N=4 on every arm), forecast RMSE, in-sample RMSE",
        "mismatches": ["ours and cuML fit the whole batch in one call; statsmodels fits one "
                       "series per call (the state-space model, L-BFGS), spread over every core with joblib",
                       "statsmodels enforce_stationarity and enforce_invertibility at its default "
                       "(True); ours and cuML have no such parameter",
                       "seed: no arm has a seed argument (maximum likelihood)"],
    },
    "ets": {
        "rows": "%d synthetic hourly series, period %d, %d fit points, %d held out" % (
            TS_SERIES, SEASON_PERIOD, SEASON_FIT, SEASON_H),
        "params": "trend additive, seasonal additive, seasonal_periods=24, "
                  "initialization_method='estimated'; ours and cuML start_periods=2, eps=2.24e-3; "
                  "statsmodels damped_trend=False, use_boxcox=False",
        "timed": "construct + fit of every series",
        "quality": "forecast RMSE, in-sample one-step RMSE (t >= 48)",
        "mismatches": ["initialization: ours 'estimated' (its default, statsmodels' definition), "
                       "statsmodels 'estimated'; cuML has only its heuristic start "
                       "(start_periods=2), so its row fits the older initialization",
                       "cuML returns no in-sample predictions; that quality cell is empty",
                       "trend: ours and cuML are additive-trend with no parameter; statsmodels "
                       "trend='additive'. eps is ours' and cuML's only; statsmodels fit() uses "
                       "its own optimizer",
                       "seed: no arm has a seed argument"],
    },
    "ivf": {
        "rows": "the classical knn lane's block (tools/knn_datasets.real_block): %d index rows, "
                "%d queries, raw" % (IVF_INDEX, IVF_QUERIES),
        "params": "IVF-Flat, n_lists=%d, n_probes=%d, k=%d, squared L2, k-means 20 iterations, "
                  "seed 7" % (IVF_NLIST, IVF_NPROBE, IVF_K),
        "timed": "build + search of every query",
        "quality": "recall@10 against a float64 NumPy brute force",
        # FAIRNESS FIX (2026-10-13 audit): the quantizer training set was each
        # library's default; now every arm trains on ours' row count. Results
        # raced before this change were wrong for this lane; apply extra scrutiny.
        "mismatches": ["quantizer training set: ours' count on every arm (ours every s-th row, "
                       "ivf_trainset_stride: 200,000 of 400,000; cuVS kmeans_trainset_fraction = "
                       "that count / n, its own strided subsample; FAISS max_points_per_centroid "
                       "= that count // n_lists, its own seeded sample)",
                       "seed: ours random_state=7, faiss cp.seed=7; cuVS IndexParams takes none"],
    },
}


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _load(name):
    path = os.path.join(HERE, name + ".py")
    spec = importlib.util.spec_from_file_location("bbm_" + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# A/B LOOP MODE (lane ab-loop-mode, 2026-11-24; tools/ab_loop.py is the contract). When bench_board hands this race a
# loop plan (environment key ab_loop.ENV), OUR arms take the plan's cap and pins through the estimator's public
# parameters before construction, and every round's fit_loop_ is read after all of the round's clocks have closed.
# Without a plan nothing here changes the command, a clock or the cell. classical2 has no lane the cap table marks
# valid today, so a capped plan for one of its lanes is refused by name (build) instead of reaching a private route.
LOOP_FAMILY = "classical2"
_LOOP_MOD = []
_LOOP_PLANS = {}


def _ab_loop():
    """tools/ab_loop.py, loaded once per process."""
    if not _LOOP_MOD:
        _LOOP_MOD.append(_load("ab_loop"))
    return _LOOP_MOD[0]


def loop_plan(lane, environ=None, family=LOOP_FAMILY):
    """The race's loop plan (ab_loop.driver_plan), read once per process, family and lane; None: loop mode off.
    ENVIRON (tests) is read directly and not cached. FAMILY: tools/bench_board_algos.py reuses these helpers."""
    if environ is not None:
        return _ab_loop().driver_plan(family, lane, environ=environ)
    if (family, lane) not in _LOOP_PLANS:
        _LOOP_PLANS[(family, lane)] = _ab_loop().driver_plan(family, lane)
    return _LOOP_PLANS[(family, lane)]


def loop_params(plan, params, ours):
    """An arm's constructor parameters under the plan: for OUR arm with a plan, ab_loop.capped_params (a copy with
    the cap and the pins; unchanged for a 'whole' plan); PARAMS itself for an opponent or without a plan."""
    if plan is None or not ours:
        return params
    return _ab_loop().capped_params(plan, params)


def loop_fit_kwargs(plan, kwargs, ours):
    """An arm's fit() keywords under the plan: ab_loop.fit_kwargs (the plan's `fit:` cap and pins; a no-op for a
    constructor cap) for OUR arm with a plan; KWARGS itself for an opponent or without a plan."""
    if plan is None or not ours:
        return kwargs
    return _ab_loop().fit_kwargs(plan, kwargs)


def loop_round(plan, model):
    """One round's loop record, read after every clock of the round has closed: the model's fit_loop_
    (ab_loop.read_fit_loop) and the planned constructor parameters as the fitted model's get_params() reports them
    (a `fit:` cap has no get_params read-back; cell_record checks its executed count instead)."""
    plan = plan or {}
    want = {k for k in set(plan.get("pin") or {}) | ({plan["param"]} if plan.get("param") else set())
            if not k.startswith(_ab_loop().FIT_PREFIX)}
    try:
        got = model.get_params() if want and hasattr(model, "get_params") else {}
    except Exception:  # noqa: BLE001  (a read-back never breaks a timing; a missing key reads '<absent>')
        got = {}
    effective = {k: got[k] for k in sorted(want) if k in got}
    return dict(call=_ab_loop().read_fit_loop(model), effective=effective)


def loop_cell(plan, rounds):
    """result["arms"][arm]["loop_mode"] (ab_loop.cell_record) from the arm's [(round, loop_round record)]: round 0 is
    the warm-up, the others the scored calls; the read-back is the last scored round's."""
    scored = [rec for r, rec in rounds if r > 0]
    warm = next((rec["call"] for r, rec in rounds if r == 0), None)
    return _ab_loop().cell_record(plan, scored[-1]["effective"] if scored else {},
                                  [rec["call"] for rec in scored], warm=warm)


_SMALL_ROWS = []


def _classical_route():
    """tools/classical_route.py, loaded once per process (lane
    flag-classical-dispatch-gate: the route beside each round's time)."""
    if not _CLASSICAL_ROUTE:
        _CLASSICAL_ROUTE.append(_load("classical_route"))
    return _CLASSICAL_ROUTE[0]


_CLASSICAL_ROUTE = []


def _small_rows():
    """tools/bench_board_small_rows.py, loaded once per process."""
    if not _SMALL_ROWS:
        _SMALL_ROWS.append(_load("bench_board_small_rows"))
    return _SMALL_ROWS[0]


def _smoke_staging():
    """tools/smoke_inproc.py when this process is the campaign smoke's worker or one of its arm servers (they serve
    the --params-only parameter probe only), else None: a timed worker returns None here without importing
    anything, so it reads its block exactly as before."""
    if os.environ.get("MOJOLEARN_SMOKE_IN_PROCESS") != str(os.getpid()):
        return None
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import smoke_inproc
    return smoke_inproc if smoke_inproc.in_process() else None


def _staged_block_inputs(SI, lane, block, race_arms=None):
    """(B, rec, D) of one classical2 block inside the smoke worker.

    smoke-fixes r14 (2026-10-14; classical2 recipes on istella STARTED at 5 s in zipfile crc32 / read_array and in
    lane_arrays' stride subsets `np.ascontiguousarray(a[idx])`: the conductor and every arm re-read the npz and
    re-took the subsets inside the recipe's timer). The block is read once per process and pinned
    (smoke_inproc.staged_npz: the C-contiguous arrays worker_ready reads; the conductor's `z[k]` are the same
    values), and the lane's arrays are taken once per (lane, block file, record) by lane_arrays itself. Every
    caller gets new dicts over the same arrays, so the parameter records are the timed path's."""
    B = SI.staged_npz(block + ".npz")
    with open(block + ".json") as fh:
        rec = json.load(fh)
    if race_arms is not None:               # the worker's record (worker_ready), keyed with it
        rec = dict(rec, race_arms=race_arms)
    key = ("more-lane-arrays", lane) + SI.file_stamp(block + ".npz") + (json.dumps(rec, sort_keys=True,
                                                                                   default=str),)
    return B, rec, dict(SI.staged(key, lambda: lane_arrays(lane, B, rec)))


def stage_inputs(lane, dataset, data):
    """The smoke worker's stage-data step for one classical2 recipe (tools/smoke_worker.py), outside every recipe's
    timer: the block (pinned) and the lane's arrays. A no-op outside the smoke worker."""
    SI = _smoke_staging()
    if SI is None:
        return {"status": "not in the smoke worker"}
    _, _, D = _staged_block_inputs(SI, lane, os.path.join(data, "%s-%s" % (block_of(lane), dataset)))
    return {"status": "ok", "staged": ["block", "lane_arrays"], "arrays": sorted(D)}


def _cap(n, cap, floor=0):
    return n if not cap else max(min(floor, n), min(n, cap))


# ---------------------------------------------------------------------------
# prep: the blocks, written once
# ---------------------------------------------------------------------------

def arma_series(n_series, n_obs, seed=SEED, phi=0.6, theta=0.3, burn=200):
    import numpy as np
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n_series, n_obs + burn))
    x = np.zeros_like(e)
    for t in range(n_obs + burn):
        x[:, t] = e[:, t]
        if t >= 1:
            x[:, t] += phi * x[:, t - 1] + theta * e[:, t - 1]
    level = rng.uniform(-2.0, 2.0, size=(n_series, 1))
    return np.ascontiguousarray((x[:, burn:] + level).astype(np.float32))


def seasonal_series(n_series, n_obs, period=SEASON_PERIOD, seed=SEED):
    import numpy as np
    rng = np.random.default_rng(seed)
    t = np.arange(n_obs, dtype=np.float64)[None, :]
    level = rng.uniform(50.0, 150.0, size=(n_series, 1))
    slope = rng.uniform(-0.01, 0.02, size=(n_series, 1))
    amp = rng.uniform(5.0, 20.0, size=(n_series, 1))
    phase = rng.uniform(0.0, 2 * np.pi, size=(n_series, 1))
    noise = rng.normal(0.0, 1.0, size=(n_series, n_obs))
    y = level + slope * t + amp * np.sin(2 * np.pi * t / period + phase) + noise
    return np.ascontiguousarray(y.astype(np.float32))


def prep(args):
    import numpy as np
    ctd = _load("classical_two_datasets")
    lanes = [l for l in args.lanes.split(",") if l]
    for l in lanes:
        if l not in LANES:
            raise SystemExit("unknown lane %r; choose from %s" % (l, ",".join(LANE_ORDER)))
    datasets = [d for d in args.datasets.split(",") if d]
    cap = int(args.max_rows) if args.max_rows else None
    os.makedirs(args.data, exist_ok=True)
    blocks = sorted({block_of(l) for l in lanes})
    base = {"rule": "tools/bench_board_more.py prep", "smoke_max_rows": cap, "seed": SEED}
    if "arma" in blocks:
        n = _cap(ARMA_FIT, cap, 200) + ARMA_H
        Y = arma_series(TS_SERIES, n)
        ctd._write_block(args.data, "arma-synthetic", {"Y": Y}, dict(
            base, block="arma", dataset="synthetic", series=TS_SERIES, n_obs=n, h=ARMA_H,
            generator="ARMA(1,1) phi 0.6 theta 0.3, 200 burn-in, level U(-2,2), default_rng(7)"))
    if "seasonal" in blocks:
        n = _cap(SEASON_FIT, cap, SEASON_PERIOD * 8) + SEASON_H
        Y = seasonal_series(TS_SERIES, n)
        ctd._write_block(args.data, "seasonal-synthetic", {"Y": Y}, dict(
            base, block="seasonal", dataset="synthetic", series=TS_SERIES, n_obs=n, h=SEASON_H,
            period=SEASON_PERIOD,
            generator="level U(50,150) + slope U(-.01,.02) t + amp U(5,20) sin(2 pi t/24 + "
                      "phase) + N(0,1), default_rng(7)"))
    table = [b for b in blocks if b in ("manifold", "cls", "reg", "tsvd", "ivf")]
    if not table:
        return 0
    # --inputs verify-fixtures (the release measurement smoke only): every block from the identity verification's
    # fixture `base` through the one helper (tools/smoke_inputs.py prep_sources), never from the dataset files
    harness, knn_ds = _load("smoke_inputs").prep_sources(getattr(args, "inputs", None) or "datasets",
                                                         ctd._module("speed_gbdt_arm"), None)
    for ds in datasets:
        if ds not in ("taxi", "istella"):
            continue
        t0 = time.perf_counter()
        drec = dict(base, dataset=ds, data_root=harness.data_root())
        loaded = {}

        def load(regression):
            if regression not in loaded:
                if ds == "taxi":
                    d = harness.load_taxi("shipped", regression=regression)
                    loaded[regression] = (ctd._taxi_numeric(harness, d.X_train),
                                          ctd._taxi_numeric(harness, d.X_test),
                                          np.asarray(d.y_train), np.asarray(d.y_test),
                                          "speed_gbdt_arm.load_taxi('shipped', regression=%s), "
                                          "TAXI_NUMERIC columns" % regression)
                else:
                    d = harness.load_istella("shipped", regression=True)
                    ytr, yte = np.asarray(d.y_train), np.asarray(d.y_test)
                    if not regression:
                        ytr, yte = (ytr > 0).astype(np.float32), (yte > 0).astype(np.float32)
                    loaded[regression] = (d.X_train, d.X_test, ytr, yte,
                                          "speed_gbdt_arm.load_istella('shipped', regression=True)"
                                          + ("" if regression else ", label relevance > 0"))
            return loaded[regression]

        for blk in table:
            if blk == "ivf":
                knn_ds = knn_ds or ctd._module("knn_datasets")
                b = knn_ds.real_block(ds, n_index=_cap(IVF_INDEX, cap, 2048),
                                      n_queries=_cap(IVF_QUERIES, cap and max(64, cap // 50), 64))
                index, bad_i = ctd.clean_sentinel(b["index"])
                queries, bad_q = ctd.clean_sentinel(b["queries"])
                ctd._write_block(args.data, "ivf-" + ds, {"index": index, "queries": queries}, dict(
                    drec, block="ivf", loader="knn_datasets.real_block(%r)" % ds,
                    index_rows=b["index_rows"], query_rows=b["query_rows"],
                    sentinel_cells_replaced={"index": bad_i, "queries": bad_q}, scaling="none"))
                continue
            regression = blk != "cls"
            xtr, xte, ytr, yte, loader = load(regression)
            if blk == "manifold":
                idx = ctd.stride_rows(xtr.shape[0], _cap(MANIFOLD_ROWS, cap, 64))
                X, bad = ctd.clean_sentinel(xtr[idx])
                (X,) = ctd.standardize(X)
                ctd._write_block(args.data, "manifold-" + ds, {"X": X}, dict(
                    drec, block="manifold", loader=loader,
                    rows="stride sample of %d of %d train rows" % (X.shape[0], xtr.shape[0]),
                    sentinel_cells_replaced={"X": bad}, scaling="standardized by these rows"))
            elif blk == "tsvd":
                idx = ctd.stride_rows(xtr.shape[0], _cap(TSVD_ROWS, cap, 64))
                X, bad = ctd.clean_sentinel(xtr[idx])
                ctd._write_block(args.data, "tsvd-" + ds, {"X": X}, dict(
                    drec, block="tsvd", loader=loader,
                    rows="stride sample of %d of %d train rows" % (X.shape[0], xtr.shape[0]),
                    sentinel_cells_replaced={"X": bad}, scaling="none"))
            else:
                fi = ctd.stride_rows(xtr.shape[0], _cap(LIN_ROWS, cap, 256))
                ei = ctd.stride_rows(xte.shape[0], _cap(EVAL_ROWS, cap, 256))
                X, bad_x = ctd.clean_sentinel(xtr[fi])
                Xq, bad_q = ctd.clean_sentinel(xte[ei])
                X, Xq = ctd.standardize(X, Xq)
                y = np.ascontiguousarray(np.asarray(ytr)[fi], dtype=np.float32)
                yq = np.ascontiguousarray(np.asarray(yte)[ei], dtype=np.float32)
                if blk == "cls" and len(np.unique(y)) != 2:
                    raise RuntimeError("cls-%s: the fit rows do not hold both classes" % ds)
                ctd._write_block(args.data, "%s-%s" % (blk, ds), {"X": X, "y": y, "Xq": Xq, "yq": yq}, dict(
                    drec, block=blk, loader=loader,
                    fit_rows="stride sample of %d of %d train rows" % (X.shape[0], xtr.shape[0]),
                    eval_rows="stride sample of %d of %d test rows" % (Xq.shape[0], xte.shape[0]),
                    target=("binary" if blk == "cls" else "real"),
                    sentinel_cells_replaced={"X": bad_x, "Xq": bad_q},
                    scaling="standardized by the fit rows (float64 mean and std)"))
        loaded.clear()
        print("MORE-PREP dataset=%s seconds=%.1f" % (ds, time.perf_counter() - t0), flush=True)
    return 0


# ---------------------------------------------------------------------------
# Each lane's arrays: the SAME rows for every arm and for the quality pass
# ---------------------------------------------------------------------------

#: the gmm lane's reg_covar per dataset, the same on every arm
#: (LANE_CONFIG['gmm']['reg_covar'] gives the measurement behind it)
GMM_REG_COVAR = {"taxi": 1e-6, "istella": 3e-3}


def _gmm_reg_covar(rec):
    return GMM_REG_COVAR[(rec or {}).get("dataset")]


def drop_constant_columns(D):
    """X and Xq without the columns constant on X (the fit rows): the same
    columns for every arm, removed before the clock. A full-covariance mixture
    over a constant column is singular (LANE_CONFIG['gmm']['data'])."""
    import numpy as np
    X = D["X"]
    keep = np.flatnonzero(X.max(axis=0) != X.min(axis=0))
    if keep.shape[0] == X.shape[1]:
        return D
    out = dict(D)
    for k in ("X", "Xq"):
        if k in out:
            out[k] = np.ascontiguousarray(out[k][:, keep])
    out["_dropped_constant_columns"] = int(X.shape[1] - keep.shape[0])
    return out


def shape_desc(D):
    """'X 100000x200; Xq ...' for the race record. Not every value is an array:
    the gmm lane also carries its dropped-column count (an int)."""
    return "; ".join("%s %s" % (k, "x".join(str(s) for s in v.shape) if hasattr(v, "shape") else v)
                     for k, v in sorted(D.items()))


def lane_arrays(lane, B, rec=None):
    """The arrays one lane reads from its block, subsets taken by stride (the
    same rows for every arm and for the conductor's quality pass)."""
    import numpy as np

    def sub(a, m):
        m = min(m, a.shape[0])
        idx = (np.arange(m, dtype=np.int64) * a.shape[0]) // m
        return np.ascontiguousarray(a[idx])

    blk = block_of(lane)
    if blk in ("arma", "seasonal"):
        Y = B["Y"]
        h = ARMA_H if blk == "arma" else SEASON_H
        return {"Yfit": np.ascontiguousarray(Y[:, :-h]), "Yhold": np.ascontiguousarray(Y[:, -h:])}
    if blk == "ivf":
        return {"index": B["index"], "queries": B["queries"]}
    if blk in ("manifold", "tsvd"):
        return {"X": B["X"]}
    X, y, Xq, yq = B["X"], B["y"], B["Xq"], B["yq"]
    if lane in ("knn-clf", "knn-reg"):
        return {"X": sub(X, KNN_FIT), "y": sub(y, KNN_FIT), "Xq": sub(Xq, KNN_QUERIES),
                "yq": sub(yq, KNN_QUERIES)}
    if lane in ("spectral", "agglomerative"):
        return {"X": sub(X, CLUSTER_ROWS)}
    if lane == "gmm":
        if (rec or {}).get("full_dataset_coverage") is True:
            # An explicitly complete input recipe must not regain the legacy
            # diagnostic GMM row caps in either the worker or its quality pass.
            # Keep the same constant-column policy on every measurement arm.
            if (rec.get("fit_rows") != [0, X.shape[0]]
                    or rec.get("fit_rows_available") != X.shape[0]
                    or rec.get("eval_rows_available") != Xq.shape[0]):
                raise ValueError("Full GMM recipe does not attest complete fit/eval rows")
            return drop_constant_columns({"X": X, "Xq": Xq})
        return drop_constant_columns({"X": sub(X, GMM_FIT), "Xq": sub(Xq, GMM_EVAL)})
    if lane in ("gpr", "gpc"):
        return {"X": sub(X, GP_FIT), "y": sub(y, GP_FIT), "Xq": sub(Xq, GP_EVAL), "yq": sub(yq, GP_EVAL)}
    if lane in ("svr", "kernel-ridge"):
        return {"X": sub(X, KERNEL_FIT), "y": sub(y, KERNEL_FIT), "Xq": sub(Xq, KERNEL_EVAL),
                "yq": sub(yq, KERNEL_EVAL)}
    if lane in ("nystroem", "rbf-sampler"):
        Xk = sub(X, KAPPROX_ROWS)
        return {"X": Xk, "Xcheck": np.ascontiguousarray(Xk[:KAPPROX_CHECK])}
    return {"X": X, "y": y, "Xq": Xq, "yq": yq}


def gamma_of(D):
    return 1.0 / float(D["X"].shape[1])


def length_scale_of(D):
    return float(D["X"].shape[1]) ** 0.5


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

class Runner:
    """`call` is timed; `outputs` is run after the clock, once per round."""

    def __init__(self, info, call, outputs, sync=None, params=None, model_for_hash=None, fixed_params=None):
        self.model_for_hash = model_for_hash
        self.info, self._call, self._outputs, self._sync = info, call, outputs, sync
        # the constructed estimator (or a declared dict for a function arm);
        # the worker sends its tools/bench_board_params.py record
        self.params = params
        # Settings the harness adds to the probe's record because the estimator
        # fixes them internally and has no constructor parameter for them (ivf:
        # kmeans_trainset_fraction). The timed estimator's read-back carries the
        # same entries, so the preflight/fitted comparison
        # (bench_board_evidence.py "actual fitted estimator settings changed")
        # compares like with like.
        self.fixed_params = dict(fixed_params or {})

    def call(self):
        self._call()

    def sync(self):
        if self._sync:
            self._sync()

    def outputs(self):
        return self._outputs()

    def fitted_readback(self):
        # The parameter probe is a different, unfitted instance. Read the
        # estimator whose fit was actually timed, never that probe's counters.
        model = self.model_for_hash() if callable(self.model_for_hash) else None
        # board-smoke-3 (2026-11-16): the same record function as the preflight (worker "params",
        # params_record: array-valued settings as their sha256 digest). BP.arm_record wrote an array
        # setting as its repr, so ETS (endog=Y) was refused "actual fitted estimator settings changed
        # after preflight" with every setting equal (box smoke of d95f805cce, classical2/ets/synthetic).
        record = _load("classical_two_datasets").params_record(model) if model is not None else None
        if record is not None and self.fixed_params:
            record["params"].update(self.fixed_params)
        return dict(parameters=record, iterations=_load("bench_board_probe").iteration_receipt(model))


def _np():
    import numpy as np
    return np


def _host(a):
    if type(a).__module__.split(".")[0] == "cudf":
        # cuML 26.08 HoltWinters.forecast returns a cuDF frame even when the
        # fit input is CuPy. cuDF rejects implicit NumPy conversion; explicitly
        # copy its values to the host, preserving dtype and shape for the
        # existing series-major quality normalization below.
        return a.to_numpy(copy=True)
    ctd = _load("classical_two_datasets")
    return ctd._to_host(a)


def _expected_mode():
    return os.environ.get("MOJOLEARN_NUMERIC_MODE", "identical").strip().lower()


def _mode_readback(ml, est, binding):
    """The tier `est` runs on, read back from the binary: the mixin's
    `numeric_mode_used()`, else the lane binding's own constant through a
    probe of the same mixin (the classes without it resolve the process tier
    from the same `_backend.binding` call)."""
    fn = getattr(est, "numeric_mode_used", None)
    if callable(fn):
        return fn(), "numeric_mode_used()"
    from mojolearn import _backend
    name = getattr(est, "_BINDING", None) or binding
    mod = _backend.binding(name, None)
    short = mod.__name__.rsplit(".", 1)[-1]
    getter = getattr(mod, _backend._vendor_fn(short).removesuffix("_vendor") + "_numeric_mode", None)
    if getter is not None:
        return _backend._CODE_MODE[getter()], "%s numeric_mode constant" % name
    # 0.8.22's _mojolearn_solver and _mojolearn_tsa carry no numeric-mode
    # constant: the tier is read from the directory the loaded binary sits in.
    here = os.path.dirname(os.path.abspath(getattr(mod, "__file__", "") or ""))
    for m in ("fast", "identical"):
        if here == os.path.abspath(_backend.tier_dir(m)):
            return m, "%s has no numeric-mode constant; tier from its directory %s" % (name, here)
    return "unknown (%s)" % here, "%s tier directory not recognized" % name


def _ours(lane, est):
    import mojolearn as ml
    want = _expected_mode()
    mode, how = _mode_readback(ml, est, LANES[lane][1])
    info = {"library": "mojolearn", "version": getattr(ml, "__version__", "unknown"),
            "numeric_mode_env": os.environ.get("MOJOLEARN_NUMERIC_MODE"),
            "numeric_mode_used": mode, "numeric_mode_how": how, "device": "gpu",
            "module_path": getattr(ml, "__file__", None), "pre_clock_fit": False,
            "input_home": "host"}
    try:
        info["vendor_used"] = ml.vendor()
    except Exception as exc:  # noqa: BLE001
        info["vendor_used"] = "unavailable (%r)" % (exc,)
    if mode != want:
        raise RuntimeError("REFUSED: ours is not %s: the binary reads back %r" % (want.upper(), mode))
    return info


def _sk_info():
    ctd = _load("classical_two_datasets")
    try:
        ctd._sklearn_pools_touch()
    except Exception:  # noqa: BLE001
        pass
    return ctd._sklearn_info()


def _cuml(arrays, library="cuml"):
    ctd = _load("classical_two_datasets")
    dev, info = ctd._cuml_setup(arrays, library=library)
    return dev, info, ctd._cupy_sync


def build(lane, arm, D, rec):
    """The runner for (lane, arm) on the lane's arrays D."""
    np = _np()
    S = {}
    if (lane, arm) in REFUSED:            # FAIRNESS FIX (2026-10-13 audit): see REFUSED
        raise RuntimeError("REFUSED: %s is not raced on %s: %s" % (arm, lane, REFUSED[(lane, arm)]))
    if arm in ("ours", "ours-fast"):
        plan = loop_plan(lane)
        if plan is not None and plan.get("mode") == "capped":
            # A/B LOOP MODE: no classical2 lane builds its estimator from a parameter dict the cap could enter
            raise RuntimeError("REFUSED: loop mode: classical2/%s has no constructor-parameter route for the cap "
                               "%s=%s in this driver; tools/ab_loop_caps.tsv must mark it not valid, or the lane "
                               "gets one" % (lane, plan.get("param"), plan.get("k")))
        return _build_ours(lane, D, rec, S)
    if arm == "sklearn-cpu":
        return _build_sklearn(lane, D, rec, S)
    if arm in ("umap-learn-cpu", "umap-learn-cpu-unseeded"):
        import umap
        seeded = arm == "umap-learn-cpu"
        info = _sk_info()
        info.update(library="umap-learn", version=umap.__version__)
        kw = _umap_kw()
        kw.update(random_state=SEED if seeded else None, n_jobs=-1)
        info["config"] = "umap.UMAP(%s)" % ", ".join("%s=%r" % kv for kv in sorted(kw.items()))
        if seeded:
            info["threads_note"] = "random_state set: umap-learn runs one thread (its rule)"

        # FAIRNESS FIX (2026-10-13 audit): umap-learn built its k-NN graph by
        # NN-descent (approximate; its choice above 4,096 rows) while ours (and
        # cuML, build_algo='brute_force_knn') use the exact k-NN: a different
        # algorithm for that stage. umap-learn now gets the exact k-NN through
        # its documented precomputed_knn=(indices, distances) input, computed
        # INSIDE its clock by scikit-learn's brute-force NearestNeighbors (every
        # core), so its timed work is the exact graph plus its own UMAP. Results
        # raced before this change were wrong for this lane; apply extra scrutiny.
        from sklearn.neighbors import NearestNeighbors
        info["config"] += ("; k-NN: sklearn NearestNeighbors(n_neighbors=%d, algorithm='brute', "
                           "n_jobs=-1).kneighbors(X) inside the clock, passed as precomputed_knn"
                           % UMAP_NEIGHBORS)

        def call():
            nn = NearestNeighbors(n_neighbors=UMAP_NEIGHBORS, algorithm="brute", metric="euclidean",
                                  n_jobs=-1).fit(D["X"])
            dist, ind = nn.kneighbors(D["X"])
            S["e"] = umap.UMAP(precomputed_knn=(ind, dist), **kw).fit(D["X"]).embedding_
        return Runner(info, call, lambda: {"embedding": np.asarray(S["e"], dtype=np.float32)},
                      params=umap.UMAP(**kw))
    if arm == "statsmodels-cpu":
        return _build_statsmodels(lane, D, rec, S)
    if arm == "faiss-cpu":
        import faiss
        info = {"library": "faiss", "version": faiss.__version__, "device": "cpu",
                "pre_clock_fit": False, "input_home": "host",
                "omp_threads": faiss.omp_get_max_threads(),
                "config": "IndexIVFFlat(IndexFlatL2(d), d, %d, METRIC_L2); cp.niter=20, cp.seed=7, "
                          "cp.max_points_per_centroid=ours' training rows // n_lists; "
                          "train + add + search, nprobe=%d, k=%d" % (IVF_NLIST, IVF_NPROBE, IVF_K)}
        info.update(_load("classical_two_datasets")._host_info())
        X, Q = D["index"], D["queries"]
        nlist = min(IVF_NLIST, X.shape[0] // 4)
        # FAIRNESS FIX (2026-10-13 audit): FAISS trained on its default sample
        # (256 rows per list); it now trains on ours' count. Results raced before
        # this change were wrong for this lane; apply extra scrutiny.
        per_list = max(1, _ours_ivf_train_rows(X.shape[0], nlist) // nlist)
        declared = {"__library__": "faiss", "seed": SEED, "nlist": nlist,
                    "nprobe": min(IVF_NPROBE, nlist), "n_neighbors": IVF_K,
                    "metric": "sqeuclidean", "kmeans_n_iters": 20,
                    "max_points_per_centroid": per_list}

        def call():
            d = X.shape[1]
            quant = faiss.IndexFlatL2(d)
            index = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_L2)
            index.cp.niter = 20
            index.cp.seed = SEED
            index.cp.max_points_per_centroid = per_list
            index.train(X)
            index.add(X)
            index.nprobe = min(IVF_NPROBE, nlist)
            _dist, ind = index.search(Q, IVF_K)
            S["ind"], S["keep"] = ind, (quant, index)
        return Runner(info, call, lambda: {"ind": np.asarray(S["ind"], dtype=np.int64)},
                      params=declared)
    # FAIRNESS FIX (2026-10-13 audit): hipvs-gpu is hipVS (AMD's cuVS port, the same `cuvs`
    # API) on AMD, the same code and pinned settings as cuvs-gpu; AMD raced faiss on the CPU
    # only. The upload helper no longer imports cuML (AMD has none). UNVERIFIED AT RUNTIME on
    # AMD (2026-10-13). Results raced before this change were wrong for this lane; apply extra
    # scrutiny.
    if arm in ("cuvs-gpu", "hipvs-gpu"):
        from cuvs.neighbors import ivf_flat
        import cuvs
        dev, info, sync = _cuml({"index": D["index"], "queries": D["queries"]}, library="cuvs")
        info.update(library="hipvs" if arm == "hipvs-gpu" else "cuvs",
                    version=getattr(cuvs, "__version__", "unknown"),
                    config="cuvs.neighbors.ivf_flat build(IndexParams(n_lists=%d, metric='sqeuclidean', "
                           "kmeans_n_iters=20, kmeans_trainset_fraction=ours' training rows / n)) + "
                           "search(SearchParams(n_probes=%d), k=%d)"
                           % (IVF_NLIST, IVF_NPROBE, IVF_K))
        nlist = min(IVF_NLIST, D["index"].shape[0] // 4)
        # FAIRNESS FIX (2026-10-13 audit): kmeans_trainset_fraction was left at
        # cuVS's default; it is now pinned to ours' training-row count over n
        # (cuVS subsamples with a stride, as ours does). Results raced before this
        # change were wrong for this lane; apply extra scrutiny.
        frac = _ours_ivf_train_rows(D["index"].shape[0], nlist) / float(D["index"].shape[0])
        # cuVS ivf_flat IndexParams takes no seed
        # smoke-fixes (2026-10-14; classical2/ivf: "missing real library implementation read-back:
        # cuvs-gpu"): the record names the cuVS build function call() runs (cuvs.neighbors.ivf_flat.build).
        declared = {"__library__": "cuvs", "nlist": nlist, "nprobe": min(IVF_NPROBE, nlist),
                    "n_neighbors": IVF_K, "metric": "sqeuclidean", "kmeans_n_iters": 20,
                    "kmeans_trainset_fraction": frac, "__implementation__": ivf_flat.build}

        def call():
            idx = ivf_flat.build(ivf_flat.IndexParams(n_lists=nlist, metric="sqeuclidean",
                                                      kmeans_n_iters=20,
                                                      kmeans_trainset_fraction=frac), dev["index"])
            _d, ind = ivf_flat.search(ivf_flat.SearchParams(n_probes=min(IVF_NPROBE, nlist)), idx,
                                      dev["queries"], IVF_K)
            S["ind"] = ind
        return Runner(info, call, lambda: {"ind": np.asarray(_host(S["ind"]), dtype=np.int64)}, sync,
                      params=declared)
    if arm == "cuml-gpu":
        return _build_cuml(lane, D, rec, S)
    raise SystemExit("no arm %r for lane %r" % (arm, lane))


def _umap_kw():
    return dict(n_neighbors=UMAP_NEIGHBORS, n_components=2, min_dist=0.1, spread=1.0,
                n_epochs=UMAP_EPOCHS,
                metric="euclidean", init="spectral", learning_rate=1.0, repulsion_strength=1.0,
                negative_sample_rate=5, set_op_mix_ratio=1.0, local_connectivity=1.0)


def _gmm_out(np, w, m, c, n_iter):
    return {"weights": np.asarray(w, dtype=np.float64), "means": np.asarray(m, dtype=np.float64),
            "covariances": np.asarray(c, dtype=np.float64),
            "n_iter": np.array([int(n_iter)], dtype=np.int64)}


def _supervised_out(lane, np, est, Xq):
    if lane in ("logreg", "gpc"):
        P = np.asarray(_host(est.predict_proba(Xq)), dtype=np.float64)
        cls = np.asarray(_host(est.classes_), dtype=np.float64).reshape(-1)
        return {"proba1": P[:, list(cls).index(1.0)] if P.ndim == 2 else P,
                "pred": np.asarray(_host(est.predict(Xq)), dtype=np.float64).reshape(-1)}
    return {"pred": np.asarray(_host(est.predict(Xq)), dtype=np.float64).reshape(-1)}


#: smoke-fixes (2026-10-14; classical2/ets: "initialization_method missing from cuml-gpu read-back"; Andrew's rule:
#: change ours' explicit setting when the library cannot). cuML 26.08 ExponentialSmoothing has only its heuristic
#: start over start_periods (python/cuml/cuml/tsa/holtwinters.pyx:137, 265-300; no option), while ours raced
#: 'estimated' (statsmodels' definition, which also estimates the initial states). Ours' 'heuristic' (alias
#: 'cuml', bindings/mojolearn/_tsa_impl.py:113-116, 421-440) is cuML's start, so in a race against cuml-gpu ours
#: runs it, set explicitly and read back; any other race keeps 'estimated' (statsmodels' arm takes it too).
#: BIT CHANGE for ours on ets in races with cuml-gpu.
ETS_INIT_FOR_CUML = "heuristic"


def ets_initialization(rec):
    return ETS_INIT_FOR_CUML if "cuml-gpu" in (rec or {}).get("race_arms", ()) else "estimated"


def _build_ours(lane, D, rec, S, *, separate_inference=False, classical_variant=None):
    np = _np()
    import mojolearn as ml
    d = D["X"].shape[1] if "X" in D else (D["index"].shape[1] if "index" in D else None)
    X = D.get("X")
    if lane == "umap":
        make = lambda: ml.UMAP(random_state=SEED, **_umap_kw())  # noqa: E731
        def call():
            S["est"] = make()
            S["e"] = S["est"].fit_transform(X)
        out = lambda: {"embedding": np.asarray(S["e"], dtype=np.float32)}  # noqa: E731
    elif lane == "spectral-embedding":
        make = lambda: ml.SpectralEmbedding(n_components=2, affinity="nearest_neighbors",  # noqa: E731
                                            n_neighbors=10, random_state=SEED,
                                            eigen_tol=SPECTRAL_EIGEN_TOL)
        def call():
            S["est"] = make()
            S["e"] = S["est"].fit_transform(X)
        out = lambda: {"embedding": np.asarray(S["e"], dtype=np.float32)}  # noqa: E731
    elif lane == "gmm":
        make = lambda: ml.GaussianMixture(n_components=GMM_COMPONENTS, covariance_type="full",  # noqa: E731
                                          tol=1e-3, reg_covar=_gmm_reg_covar(rec), max_iter=100,
                                          init_params="kmeans", n_init=1, warm_start=False,
                                          random_state=SEED)
        call = lambda: S.update(est=make().fit(X))  # noqa: E731

        def out():
            e = S["est"]
            return _gmm_out(np, e.weights_, e.means_, e.covariances_, e.n_iter_)
    elif lane in ("tsvd",):
        make = lambda: ml.TruncatedSVD(n_components=TSVD_COMPONENTS, algorithm="covariance_eigh",  # noqa: E731
                                       n_iter=5, n_oversamples=10, tol=0.0, random_state=SEED)
        call = lambda: S.update(est=make().fit(X))  # noqa: E731
        out = lambda: {"components": np.asarray(S["est"].components_, dtype=np.float64)}  # noqa: E731
    elif lane in ("spectral", "agglomerative"):
        if lane == "spectral":
            make = lambda: ml.SpectralClustering(n_clusters=N_CLUSTERS, affinity="nearest_neighbors",  # noqa: E731
                                                 n_neighbors=10, assign_labels="kmeans",
                                                 n_init=SPECTRAL_N_INIT, n_components=N_CLUSTERS,
                                                 random_state=SPECTRAL_SEED,
                                                 eigen_tol=SPECTRAL_EIGEN_TOL)
        else:
            make = lambda: ml.AgglomerativeClustering(n_clusters=N_CLUSTERS, metric="euclidean",  # noqa: E731
                                                      connectivity="pairwise", linkage="single",
                                                      compute_full_tree="auto", distance_threshold=None)
            # C42's separate saved-dataset variant exercises the public
            # x_cluster route (per-merge distances or another supported linkage).
            # Both arms receive the same explicit settings. The existing board
            # single-linkage recipe remains its original hierarchy operation.
            # NOT COMPILED — NOT TESTED — IDENTITY NOT VERIFIED — QUALITY NOT VERIFIED — NOT MEASURED.
            if classical_variant is not None:
                make = lambda: ml.AgglomerativeClustering(**classical_variant)
        call = lambda: S.update(est=make().fit(X))  # noqa: E731
        out = lambda: {"labels": np.asarray(S["est"].labels_, dtype=np.int64).reshape(-1)}  # noqa: E731
    elif lane in ("knn-clf", "knn-reg"):
        cls = ml.KNeighborsClassifier if lane == "knn-clf" else ml.KNeighborsRegressor
        make = lambda: cls(n_neighbors=KNN_K, weights="uniform", metric="euclidean", algorithm="brute", p=2)  # noqa: E731
        # the classifier takes integer labels only (cuML's check_dtype=np.int32);
        # the cast is outside the clock, the same 0/1 values every arm reads
        yfit = D["y"].astype(np.int32) if lane == "knn-clf" else D["y"]

        def call():
            est = make()
            est.fit(X, yfit)
            S["est"] = est
            if not separate_inference:
                S["pred"] = est.predict(D["Xq"])
        out = lambda: {"pred": np.asarray(S["pred"], dtype=np.float64).reshape(-1)}  # noqa: E731
    elif lane in ("nystroem", "rbf-sampler"):
        g = gamma_of(D)
        if lane == "nystroem":
            make = lambda: ml.Nystroem(kernel="rbf", gamma=g, n_components=KAPPROX_COMPONENTS,  # noqa: E731
                                       random_state=SEED)
        else:
            make = lambda: ml.RBFSampler(gamma=g, n_components=KAPPROX_COMPONENTS, random_state=SEED)  # noqa: E731

        def call():
            est = make()
            S["z"] = est.fit_transform(X)
            S["est"] = est
        out = lambda: {"zcheck": np.asarray(S["est"].transform(D["Xcheck"]), dtype=np.float64)}  # noqa: E731
    elif lane == "arima":
        make = lambda: ml.ARIMA(order=ARIMA_ORDER, seasonal_order=ARIMA_SEASONAL, trend="c",  # noqa: E731
                                method="ml", maxiter=1000)
        call = lambda: S.update(est=make().fit(D["Yfit"]))  # noqa: E731

        def out():
            e = S["est"]
            return {"llf": np.asarray(e.llf_, dtype=np.float64).reshape(-1),
                    "forecast": np.asarray(e.forecast(ARMA_H), dtype=np.float64),
                    "insample": np.asarray(e.predict(0, D["Yfit"].shape[1]), dtype=np.float64)}
    elif lane == "ets":
        Y = D["Yfit"]
        make = lambda: ml.ExponentialSmoothing(Y, seasonal="additive", seasonal_periods=SEASON_PERIOD,  # noqa: E731
                                               start_periods=2, ts_num=Y.shape[0], eps=ETS_EPS,
                                               initialization_method=ets_initialization(rec))
        call = lambda: S.update(est=make().fit())  # noqa: E731

        def out():
            e = S["est"]
            return {"forecast": np.asarray(e.forecast(SEASON_H), dtype=np.float64).T,
                    "insample": np.asarray(e.predict(0, Y.shape[1]), dtype=np.float64).T}
    elif lane == "ivf":
        make = lambda: ml.IVFIndex(n_lists=min(IVF_NLIST, D["index"].shape[0] // 4),  # noqa: E731
                                   n_probes=min(IVF_NPROBE, IVF_NLIST, D["index"].shape[0] // 4),
                                   n_neighbors=IVF_K, kmeans_n_iters=20, metric="sqeuclidean",
                                   random_state=SEED)

        def call():
            est = make()
            est.fit(D["index"])
            S["est"] = est
            if not separate_inference:
                _dist, ind = est.search(D["queries"])
                S["ind"] = ind
        out = lambda: {"ind": np.asarray(S["ind"], dtype=np.int64)}  # noqa: E731
    else:
        g, ls = (gamma_of(D), length_scale_of(D))
        ctors = {
            # FAIRNESS FIX (2026-10-13 audit): linesearch_max_iter and cuML's lbfgs_memory were
            # each library's default (50 and 5 on both; ours fixes the memory at 5); pinned on
            # ours and cuML. Results raced before this change were wrong for this lane; apply
            # extra scrutiny.
            "logreg": lambda: ml.LogisticRegression(penalty="l2", C=1.0, tol=1e-4, max_iter=1000,
                                                    fit_intercept=True, solver="qn",
                                                    class_weight=None, linesearch_max_iter=50),
            "linearsvc": lambda: ml.LinearSVC(penalty="l2", loss="squared_hinge", C=1.0, tol=1e-4,
                                              max_iter=1000, fit_intercept=True,
                                              penalized_intercept=False, class_weight=None),
            # 'auto' resolves to 'eig' here (solver_); named, not left to resolve
            "ridge": lambda: ml.Ridge(alpha=1.0, fit_intercept=True, solver="eig"),
            # random_state stays None: ours refuses any other value (it selects
            # nothing once selection='random' is refused)
            "lasso": lambda: ml.Lasso(alpha=0.01, fit_intercept=True, max_iter=1000, tol=1e-4,
                                      selection="cyclic", solver="cd", precompute=False,
                                      positive=False, warm_start=False),
            "elasticnet": lambda: ml.ElasticNet(alpha=ENET_ALPHA, l1_ratio=0.5, fit_intercept=True,
                                                max_iter=1000, tol=1e-4, selection="cyclic",
                                                solver="cd", precompute=False, positive=False,
                                                warm_start=False),
            "linearsvr": lambda: ml.LinearSVR(epsilon=0.0, penalty="l2", loss="epsilon_insensitive",
                                              C=1.0, tol=1e-4, max_iter=1000, fit_intercept=True,
                                              penalized_intercept=False),
            "gpr": lambda: ml.GaussianProcessRegressor(
                kernel=ml.ConstantKernel(1.0) * ml.RBF(length_scale=ls) + ml.WhiteKernel(noise_level=GP_NOISE), alpha=GP_ALPHA, optimizer=None,
                normalize_y=False, n_restarts_optimizer=0, random_state=SEED),
            # random_state stays None: ours refuses any other value
            "gpc": lambda: ml.GaussianProcessClassifier(
                kernel=ml.ConstantKernel(1.0) * ml.RBF(length_scale=ls), optimizer=None,
                max_iter_predict=100, n_restarts_optimizer=0),
            "svr": lambda: ml.SVR(kernel="rbf", gamma=g, C=1.0, epsilon=0.1, tol=1e-3, degree=3,
                                  coef0=0.0, max_iter=-1, cache_size=SVR_CACHE_MB),
            "kernel-ridge": lambda: ml.KernelRidge(alpha=1.0, kernel="rbf", gamma=g, degree=3,
                                                   coef0=1.0),
        }
        make = ctors[lane]
        call = lambda: S.update(est=make().fit(X, D["y"]))  # noqa: E731
        if lane == "gpr":
            def out():
                mu, sd = S["est"].predict(D["Xq"], return_std=True)
                return {"pred": np.asarray(mu, dtype=np.float64).reshape(-1),
                        "std": np.asarray(sd, dtype=np.float64).reshape(-1)}
        else:
            out = lambda: _supervised_out(lane, np, S["est"], D["Xq"])  # noqa: E731
    probe = make()
    info = _ours(lane, probe)
    if d is not None:
        info["n_features"] = d
    params, fixed = probe, None
    if lane == "ivf":
        # smoke-fixes (2026-10-14; classical2/ivf: "kmeans_trainset_fraction missing from ours
        # read-back"): ours' IVFIndex takes no trainset option; its build fixes the coarse k-means
        # training rows at every s-th row, s = ivf_trainset_stride(n, n_lists)
        # (ivf/impl/neighbors/ivf_flat/ivf_flat_index.mojo:161-185, cuVS's own strided rule in
        # integers, :96-101), n_train = n // s of n rows (_ours_ivf_train_rows). cuVS ivf_flat takes
        # every (n / (fraction x n))-th row (cuVS 26.08 ivf_flat_build.cuh trainset_ratio), the same
        # rows at fraction = n_train / n. The record keeps ours' get_params read-back and adds that
        # fixed fraction under cuVS's name, as tools/bench_board_algos.py _ivf_pq_effective does.
        n_rows = D["index"].shape[0]
        nlist = min(IVF_NLIST, n_rows // 4)
        # ivf-params-readback (2026-11-16): the timed estimator's read-back gets the same fixed fraction
        # (Runner.fixed_params). Since 2026-10-14 only the probe's record carried it, so every IVF race whose
        # ours arm ran was refused "actual fitted estimator settings changed after preflight" (0.8.55 paper
        # 2026-10-29; box smoke of d95f805cce 2026-11-16, classical2/ivf/{taxi,istella}/rows=2000).
        fixed = {"kmeans_trainset_fraction": _ours_ivf_train_rows(n_rows, nlist) / float(n_rows)}
        params = _load("bench_board_params").arm_record(probe)
        params["params"].update(fixed)
        params["source"] += " + fixed trainset stride (ivf_trainset_stride)"
    return Runner(info, call, out, params=params, model_for_hash=lambda: S.get("est"), fixed_params=fixed)


def _build_sklearn(lane, D, rec, S):
    np = _np()
    info = _sk_info()
    X = D.get("X")
    if lane == "spectral-embedding":
        from sklearn.manifold import SpectralEmbedding
        make = lambda: SpectralEmbedding(n_components=2, affinity="nearest_neighbors", n_neighbors=10,  # noqa: E731
                                         random_state=SEED, n_jobs=-1, eigen_solver="arpack",
                                         eigen_tol=SPECTRAL_EIGEN_TOL)
        call = lambda: S.update(e=make().fit_transform(X))  # noqa: E731
        out = lambda: {"embedding": np.asarray(S["e"], dtype=np.float32)}  # noqa: E731
    elif lane == "gmm":
        from sklearn.mixture import GaussianMixture
        make = lambda: GaussianMixture(n_components=GMM_COMPONENTS, covariance_type="full", tol=1e-3,  # noqa: E731
                                       reg_covar=_gmm_reg_covar(rec), max_iter=100, init_params="kmeans", n_init=1,
                                       warm_start=False, random_state=SEED)
        # FAIRNESS FIX (2026-10-13 audit): scikit-learn's fit was promoted to
        # float64 (inside its clock) after its float32 fit refused on taxi, while
        # ours fits in float32: a different precision, and FP64 is a crippled
        # opponent (the taxi cell took 122 s for 24 iterations against Istella's
        # 7.9 s for 30). It now fits the same float32 rows as ours; if it refuses
        # (ill-defined covariance), the arm refuses by name. Results raced before
        # this change were wrong for this lane; apply extra scrutiny.
        info.update(input_dtype=str(X.dtype), fit_dtype=str(X.dtype),
                    input_conversion_inside_clock=False,
                    fit_rows=int(X.shape[0]), eval_rows=int(D["Xq"].shape[0]))

        def call():
            S.update(est=make().fit(X))

        def out():
            e = S["est"]
            return _gmm_out(np, e.weights_, e.means_, e.covariances_, e.n_iter_)
    elif lane == "tsvd":
        from sklearn.decomposition import TruncatedSVD
        make = lambda: TruncatedSVD(n_components=TSVD_COMPONENTS, algorithm="arpack", tol=0.0,  # noqa: E731
                                    n_iter=5, n_oversamples=10, random_state=SEED)
        call = lambda: S.update(est=make().fit(X))  # noqa: E731
        out = lambda: {"components": np.asarray(S["est"].components_, dtype=np.float64)}  # noqa: E731
    elif lane in ("spectral", "agglomerative"):
        if lane == "spectral":
            from sklearn.cluster import SpectralClustering
            make = lambda: SpectralClustering(n_clusters=N_CLUSTERS, affinity="nearest_neighbors",  # noqa: E731
                                              n_neighbors=10, assign_labels="kmeans",
                                              n_init=SPECTRAL_N_INIT, n_components=N_CLUSTERS,
                                              random_state=SPECTRAL_SEED, n_jobs=-1,
                                              eigen_solver="arpack", eigen_tol=SPECTRAL_EIGEN_TOL)
        else:
            from sklearn.cluster import AgglomerativeClustering
            make = lambda: AgglomerativeClustering(n_clusters=N_CLUSTERS, linkage="single",  # noqa: E731
                                                   metric="euclidean", compute_full_tree="auto",
                                                   distance_threshold=None)
        call = lambda: S.update(est=make().fit(X))  # noqa: E731
        out = lambda: {"labels": np.asarray(S["est"].labels_, dtype=np.int64).reshape(-1)}  # noqa: E731
    elif lane in ("knn-clf", "knn-reg"):
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
        cls = KNeighborsClassifier if lane == "knn-clf" else KNeighborsRegressor
        make = lambda: cls(n_neighbors=KNN_K, weights="uniform", metric="euclidean",  # noqa: E731
                           algorithm="brute", p=2, n_jobs=-1)

        def call():
            est = make()
            est.fit(X, D["y"])
            S["pred"] = est.predict(D["Xq"])
        out = lambda: {"pred": np.asarray(S["pred"], dtype=np.float64).reshape(-1)}  # noqa: E731
    elif lane in ("nystroem", "rbf-sampler"):
        from sklearn.kernel_approximation import Nystroem, RBFSampler
        g = gamma_of(D)
        if lane == "nystroem":
            # degree and coef0 are not read by the rbf kernel; set to ours' values
            make = lambda: Nystroem(kernel="rbf", gamma=g, degree=3, coef0=1.0,  # noqa: E731
                                    n_components=KAPPROX_COMPONENTS, random_state=SEED, n_jobs=-1)
        else:
            make = lambda: RBFSampler(gamma=g, n_components=KAPPROX_COMPONENTS, random_state=SEED)  # noqa: E731

        def call():
            est = make()
            S["z"] = est.fit_transform(X)
            S["est"] = est
        out = lambda: {"zcheck": np.asarray(S["est"].transform(D["Xcheck"]), dtype=np.float64)}  # noqa: E731
    else:
        from sklearn import gaussian_process as gp, kernel_ridge, linear_model as lm, svm
        g, ls = gamma_of(D), length_scale_of(D)
        K = gp.kernels
        ctors = {
            "logreg": lambda: lm.LogisticRegression(penalty="l2", C=1.0, tol=1e-4, max_iter=1000,
                                                    fit_intercept=True, solver="lbfgs",
                                                    class_weight=None, random_state=SEED),
            "linearsvc": lambda: svm.LinearSVC(penalty="l2", loss="squared_hinge", C=1.0, tol=1e-4,
                                               max_iter=1000, fit_intercept=True, dual="auto",
                                               intercept_scaling=1.0, class_weight=None,
                                               random_state=SEED),
            # 'auto' is 'cholesky' for this dense input; named, not left to resolve
            "ridge": lambda: lm.Ridge(alpha=1.0, fit_intercept=True, solver="cholesky",
                                      positive=False, random_state=SEED),
            # FAIRNESS FIX (2026-10-13 audit): precompute=False ran scikit-learn's row sweeps
            # against ours' Gram sweeps; precompute=True is its Gram coordinate descent, ours'
            # algorithm. Results raced before this change were wrong for these lanes; apply
            # extra scrutiny.
            "lasso": lambda: lm.Lasso(alpha=0.01, fit_intercept=True, max_iter=1000, tol=1e-4,
                                      selection="cyclic", precompute=True, positive=False,
                                      warm_start=False, random_state=SEED),
            "elasticnet": lambda: lm.ElasticNet(alpha=ENET_ALPHA, l1_ratio=0.5, fit_intercept=True,
                                                max_iter=1000, tol=1e-4, selection="cyclic",
                                                precompute=True, positive=False,
                                                warm_start=False, random_state=SEED),
            "linearsvr": lambda: svm.LinearSVR(epsilon=0.0, loss="epsilon_insensitive", C=1.0,
                                               tol=1e-4, max_iter=1000, fit_intercept=True,
                                               intercept_scaling=1.0, dual=True, random_state=SEED),
            "gpr": lambda: gp.GaussianProcessRegressor(
                kernel=K.ConstantKernel(1.0) * K.RBF(length_scale=ls) + K.WhiteKernel(noise_level=GP_NOISE), alpha=GP_ALPHA, optimizer=None,
                normalize_y=False, n_restarts_optimizer=0, random_state=SEED),
            "gpc": lambda: gp.GaussianProcessClassifier(
                kernel=K.ConstantKernel(1.0) * K.RBF(length_scale=ls), optimizer=None,
                max_iter_predict=100, n_restarts_optimizer=0, random_state=SEED),
            "svr": lambda: svm.SVR(kernel="rbf", gamma=g, C=1.0, epsilon=0.1, tol=1e-3, degree=3,
                                   coef0=0.0, max_iter=-1, shrinking=True, cache_size=SVR_CACHE_MB),
            "kernel-ridge": lambda: kernel_ridge.KernelRidge(alpha=1.0, kernel="rbf", gamma=g,
                                                             degree=3, coef0=1.0),
        }
        if lane not in ctors:
            raise SystemExit("no sklearn-cpu arm for lane %r" % lane)
        make = ctors[lane]
        call = lambda: S.update(est=make().fit(X, D["y"]))  # noqa: E731
        if lane == "gpr":
            def out():
                mu, sd = S["est"].predict(D["Xq"], return_std=True)
                return {"pred": np.asarray(mu, dtype=np.float64).reshape(-1),
                        "std": np.asarray(sd, dtype=np.float64).reshape(-1)}
        else:
            out = lambda: _supervised_out(lane, np, S["est"], D["Xq"])  # noqa: E731
    probe = make()
    info["config"] = repr(probe)
    return Runner(info, call, out, params=probe)


def _sm_arima_one(y):
    import warnings
    from statsmodels.tsa.arima.model import ARIMA
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(y.astype("float64"), order=ARIMA_ORDER, seasonal_order=ARIMA_SEASONAL,
                    trend="c").fit(method_kwargs={"maxiter": 1000})
    return float(res.llf), res.forecast(ARMA_H), res.fittedvalues


def _sm_ets_one(y):
    import warnings
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ExponentialSmoothing(y.astype("float64"), trend="additive", seasonal="additive",
                                   seasonal_periods=SEASON_PERIOD, damped_trend=False,
                                   use_boxcox=False, initialization_method="estimated").fit()
    return res.forecast(SEASON_H), res.fittedvalues


def _build_statsmodels(lane, D, rec, S):
    np = _np()
    import statsmodels
    from joblib import Parallel, delayed
    info = _sk_info()
    info.update(library="statsmodels", version=statsmodels.__version__)
    Y = D["Yfit"]
    fn = _sm_arima_one if lane == "arima" else _sm_ets_one
    pool = Parallel(n_jobs=-1)
    info["config"] = ("statsmodels.tsa.arima.model.ARIMA(order=(1,0,1), seasonal_order=(0,0,0,0), "
                      "trend='c').fit(method_kwargs={'maxiter': 1000})" if lane == "arima" else
                      "statsmodels.tsa.holtwinters.ExponentialSmoothing(trend='additive', "
                      "seasonal='additive', seasonal_periods=24, damped_trend=False, use_boxcox=False, "
                      "initialization_method='estimated').fit()")
    info["config"] += "; one series per fit, joblib Parallel(n_jobs=-1) over the %d series" % Y.shape[0]
    # Declared (a function per series, not an estimator): the values _sm_*_one pass.
    if lane == "arima":
        declared = {"__library__": "statsmodels", "order": list(ARIMA_ORDER),
                    "seasonal_order": list(ARIMA_SEASONAL), "trend": "c", "maxiter": 1000}
    else:
        declared = {"__library__": "statsmodels", "trend": "additive", "seasonal": "additive",
                    "seasonal_periods": SEASON_PERIOD, "damped_trend": False,
                    "initialization_method": "estimated"}

    def call():
        S["res"] = pool(delayed(fn)(Y[i]) for i in range(Y.shape[0]))

    def out():
        r = S["res"]
        if lane == "arima":
            return {"llf": np.array([x[0] for x in r], dtype=np.float64),
                    "forecast": np.array([np.asarray(x[1]) for x in r], dtype=np.float64),
                    "insample": np.array([np.asarray(x[2]) for x in r], dtype=np.float64)}
        return {"forecast": np.array([np.asarray(x[0]) for x in r], dtype=np.float64),
                "insample": np.array([np.asarray(x[1]) for x in r], dtype=np.float64)}
    # FAIRNESS FIX (2026-10-13 audit): these per-series library calls had
    # settings but no implementation identity, so smoke could not verify
    # that the opponent was a real library implementation.
    if lane == "arima":
        from statsmodels.tsa.arima.model import ARIMA
        declared["__implementation__"] = ARIMA
    else:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        declared["__implementation__"] = ExponentialSmoothing
    return Runner(info, call, out, params=declared)


def _series_major(a, n_series):
    """(n_series, t) from a cuML (t, n_series) or (n_series, t) array."""
    a = _np().asarray(a, dtype=_np().float64)
    if a.ndim == 1:
        return a.reshape(n_series, -1)
    if a.shape[0] != n_series and a.shape[1] == n_series:
        return a.T
    return a


def _build_cuml(lane, D, rec, S):
    np = _np()
    import cuml
    ctd = _load("classical_two_datasets")
    arrays = {k: v for k, v in D.items() if k in ("X", "y", "Xq")}
    if lane == "arima":
        arrays = {"Yt": np.ascontiguousarray(D["Yfit"].T)}          # cuML: (n_obs, batch)
    elif lane == "ets":
        arrays = {"Y": D["Yfit"]}                                     # cuML: (ts_num, n)
    dev, info, sync = _cuml(arrays)
    X = dev.get("X")
    out_type = {"output_type": "cupy"}

    def tolerant(cls, **kw):
        """cls with the keywords this cuML build takes; a dropped one is named
        in info['params_not_in_this_build'] (never silently)."""
        _obj, kept = ctd.construct_tolerant(cls, kw, info)
        return lambda: cls(**kept)  # noqa: E731

    if lane == "umap":
        from cuml.manifold import UMAP
        kw = _umap_kw()
        # smoke-fixes (2026-10-14; umap: "force_serial_epochs missing from ours read-back"): pinned to True,
        # cuML 26.08's own choice for a spectral fit (manifold/umap/umap.pyx:562-582, the per-vertex serial
        # kernel), so the record reads back a value, not None; bench_board_params._semantic_r5 maps it.
        kw.update(random_state=SEED, build_algo="brute_force_knn", force_serial_epochs=True, **out_type)
        make = tolerant(UMAP, **kw)
        call = lambda: S.update(e=make().fit_transform(X))  # noqa: E731
        out = lambda: {"embedding": np.asarray(_host(S["e"]), dtype=np.float32)}  # noqa: E731
    elif lane == "spectral-embedding":
        from cuml.manifold import SpectralEmbedding
        make = tolerant(SpectralEmbedding, n_components=2, affinity="nearest_neighbors",
                        n_neighbors=10, random_state=SEED, eigen_tol=SPECTRAL_EIGEN_TOL)
        call = lambda: S.update(e=make().fit_transform(X))  # noqa: E731
        out = lambda: {"embedding": np.asarray(_host(S["e"]), dtype=np.float32)}  # noqa: E731
    elif lane == "tsvd":
        from cuml.decomposition import TruncatedSVD
        make = tolerant(TruncatedSVD, n_components=TSVD_COMPONENTS, algorithm="full",
                        random_state=SEED, **out_type)
        call = lambda: S.update(est=make().fit(X))  # noqa: E731
        out = lambda: {"components": np.asarray(_host(S["est"].components_), dtype=np.float64)}  # noqa: E731
    elif lane in ("spectral", "agglomerative"):
        if lane == "spectral":
            from cuml.cluster import SpectralClustering
            make = tolerant(SpectralClustering, n_clusters=N_CLUSTERS, affinity="nearest_neighbors",
                            n_neighbors=10, n_init=SPECTRAL_N_INIT, n_components=N_CLUSTERS,
                            random_state=SPECTRAL_SEED, eigen_tol=SPECTRAL_EIGEN_TOL)
        else:
            from cuml.cluster import AgglomerativeClustering
            make = tolerant(AgglomerativeClustering, n_clusters=N_CLUSTERS, metric="euclidean",
                            linkage="single", connectivity="pairwise", **out_type)
        call = lambda: S.update(est=make().fit(X))  # noqa: E731
        out = lambda: {"labels": np.asarray(_host(S["est"].labels_), dtype=np.int64).reshape(-1)}  # noqa: E731
    elif lane in ("knn-clf", "knn-reg"):
        from cuml.neighbors import KNeighborsClassifier, KNeighborsRegressor
        cls = KNeighborsClassifier if lane == "knn-clf" else KNeighborsRegressor
        make = tolerant(cls, n_neighbors=KNN_K, weights="uniform", metric="euclidean",
                        algorithm="brute", p=2, **out_type)

        def call():
            est = make()
            est.fit(X, dev["y"])
            S["pred"] = est.predict(dev["Xq"])
        out = lambda: {"pred": np.asarray(_host(S["pred"]), dtype=np.float64).reshape(-1)}  # noqa: E731
    elif lane == "arima":
        from cuml.tsa.arima import ARIMA
        nb = D["Yfit"].shape[0]
        make = tolerant(ARIMA, endog=dev["Yt"], order=ARIMA_ORDER, seasonal_order=ARIMA_SEASONAL,
                        fit_intercept=True, output_type="numpy")
        arima_fit_kw = dict(method="ml", maxiter=1000)

        def call():
            est = make()
            est.fit(**arima_fit_kw)
            S["est"] = est

        def read_back(est):
            # smoke-fixes (2026-10-14; arima: "max_iter, method, order, seasonal_order, trend missing from
            # cuml-gpu read-back", "missing real library implementation read-back: cuml-gpu"): cuML 26.08
            # ARIMA.get_params raises NotImplementedError (tsa/arima.pyx:596-603). Record what the
            # constructed object holds, its ARIMAOrder (p, d, q, P, D, Q, s, k = fit_intercept, n_exog;
            # arima.pyx:365-372, a dict on the Python object) and simple_differencing (arima.pyx:374), plus
            # the fit keywords call() passes (arima.pyx:860-866), and name the ARIMA class.
            o = est.order
            get = (lambda name: o[name]) if isinstance(o, dict) else (lambda name: getattr(o, name))
            return dict(arima_fit_kw, __library__="cuml", __implementation__=type(est),
                        order=[int(get(n)) for n in ("p", "d", "q")],
                        seasonal_order=[int(get(n)) for n in ("P", "D", "Q", "s")],
                        fit_intercept=bool(get("k")), n_exog=int(get("n_exog")),
                        simple_differencing=bool(est.simple_differencing),
                        output_type=getattr(est, "output_type", None), verbose=getattr(est, "verbose", None))

        def out():
            e = S["est"]
            return {"llf": np.asarray(_host(e.llf), dtype=np.float64).reshape(-1),
                    "forecast": _series_major(_host(e.forecast(ARMA_H)), nb),
                    "insample": _series_major(_host(e.predict(0, D["Yfit"].shape[1])), nb)}
    elif lane == "ets":
        from cuml import ExponentialSmoothing
        nb = D["Yfit"].shape[0]
        make = tolerant(ExponentialSmoothing, endog=dev["Y"], seasonal="additive",
                        seasonal_periods=SEASON_PERIOD, start_periods=2, ts_num=nb, eps=ETS_EPS)
        call = lambda: S.update(est=make().fit())  # noqa: E731

        def out():
            return {"forecast": _series_major(_host(S["est"].forecast(SEASON_H)), nb)}
    else:
        from cuml import linear_model as lm, svm
        g = gamma_of(D)
        ctors = {
            "logreg": (lm.LogisticRegression, dict(penalty="l2", C=1.0, tol=1e-4, max_iter=1000,
                                                   fit_intercept=True, solver="qn",
                                                   class_weight=None, linesearch_max_iter=50,
                                                   lbfgs_memory=5)),  # ours fixes 5 (linear_model.py)
            "linearsvc": (svm.LinearSVC, dict(penalty="l2", loss="squared_hinge", C=1.0, tol=1e-4,
                                              max_iter=1000, fit_intercept=True,
                                              penalized_intercept=False, class_weight=None)),
            "ridge": (lm.Ridge, dict(alpha=1.0, fit_intercept=True, solver="eig")),
            "lasso": (lm.Lasso, dict(alpha=0.01, fit_intercept=True, max_iter=1000, tol=1e-4,
                                     selection="cyclic", solver="cd")),
            "elasticnet": (lm.ElasticNet, dict(alpha=ENET_ALPHA, l1_ratio=0.5, fit_intercept=True,
                                               max_iter=1000, tol=1e-4, selection="cyclic",
                                               solver="cd")),
            "linearsvr": (svm.LinearSVR, dict(epsilon=0.0, penalty="l2", loss="epsilon_insensitive",
                                              C=1.0, tol=1e-4, max_iter=1000, fit_intercept=True,
                                              penalized_intercept=False)),
            "svr": (svm.SVR, dict(kernel="rbf", gamma=g, C=1.0, epsilon=0.1, tol=1e-3, degree=3,
                                  coef0=0.0, max_iter=-1, cache_size=SVR_CACHE_MB)),
            "kernel-ridge": (cuml.KernelRidge, dict(alpha=1.0, kernel="rbf", gamma=g, degree=3,
                                                    coef0=1.0)),
        }
        if lane not in ctors:
            raise SystemExit("no cuml-gpu arm for lane %r" % lane)
        cls, kw = ctors[lane]
        make = tolerant(cls, **kw, **out_type)
        call = lambda: S.update(est=make().fit(X, dev["y"]))  # noqa: E731
        out = lambda: _supervised_out(lane, np, S["est"], dev["Xq"])  # noqa: E731
    probe = make()
    info["config"] = repr(probe)
    if lane == "arima":
        # the ARIMA record (read_back above): cuML's get_params cannot read this object
        info["config"] = "ARIMA(%r).fit(%r)" % (read_back(probe), arima_fit_kw)
        return Runner(info, call, out, sync, params=read_back(probe), model_for_hash=lambda: S.get("est"))
    return Runner(info, call, out, sync, params=probe, model_for_hash=lambda: S.get("est"))


def worker_ready(args):
    """The worker's ready stage: load the block, construct the arm, read its parameters back. Returns
    (runner, B, rec, message): the ready message, or an error message with runner None. The worker subprocess
    and the smoke's in-process probe (probe_ready) both run exactly this."""
    np = _np()
    block = os.path.join(args.data, "%s-%s" % (block_of(args.lane), args.dataset))
    try:
        # the race's whole arm list (a setting of ours may depend on which opponent it is paired with)
        race_arms = [a for a in (getattr(args, "race_arms", "") or "").split(",") if a]
        SI = _smoke_staging()
        if SI is not None:                  # smoke-fixes r14: once per smoke worker (_staged_block_inputs)
            B, rec, D = _staged_block_inputs(SI, args.lane, block, race_arms=race_arms)
        else:
            with np.load(block + ".npz") as z:
                B = {k: np.ascontiguousarray(z[k]) for k in z.files}
            with open(block + ".json") as fh:
                rec = json.load(fh)
            rec = dict(rec, race_arms=race_arms)
            D = lane_arrays(args.lane, B, rec)
        runner = build(args.lane, args.arm, D, rec)
        # the parameters this arm really got, read back from what it constructed
        params = _load("classical_two_datasets").params_record(runner.params)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        return None, None, None, {"event": "error", "stage": "ready", "error": repr(exc)}
    except SystemExit as exc:  # a missing arm refuses by SystemExit
        import traceback
        traceback.print_exc()
        return None, None, None, {"event": "error", "stage": "ready", "error": repr(exc)}
    if isinstance(runner.info, dict):   # the arm's own library version and GPU (the store's key)
        runner.info.update(_load("bench_board_probe").library_identity(runner.info))
    return runner, B, rec, {"event": "ready", "info": runner.info, "pid": os.getpid(), "params": params}


def probe_ready(argv):
    """The smoke's in-process parameter probe (tools/smoke_inproc.py): a worker's argv, its ready message."""
    return worker_ready(build_parser().parse_args(argv))[3]


def worker(args):
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def say(obj):
        proto.write(json.dumps(obj, sort_keys=True, default=str) + "\n")
        proto.flush()

    np = _np()
    runner, B, rec, msg = worker_ready(args)
    say(msg)
    if runner is None:
        return 1
    # peak memory per round, reset and read OUTSIDE the clock
    mem = _load("bench_board_probe").MemProbe((runner.info or {}).get("device", "gpu"),
        library=(runner.info or {}).get("library") or "?", arm=args.arm)
    last = None
    # SMALL ROWS (Andrew, 2026-11-15; tools/bench_board_small_rows.py): our FIRST SCORED call's time decides
    # how many consecutive calls the one scored run makes (20 under 10 ms, else 1); the warmup does not
    # decide (it carries start-up and kernel compilation)
    small = _small_rows()
    # A/B LOOP MODE: the race's plan, read once in this process (None: off); our arm only
    plan = loop_plan(args.lane) if args.arm in ("ours", "ours-fast") else None
    for line in sys.stdin:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "round":
            r = int(parts[1])
            try:
                mem.start()
                # WHOLE OPERATION IN THE CLOCK, the only clock (orchestrator decision 2026-11-30, from Andrew's "every
                # row is one call, end to end"; was MOJOLEARN_BENCH_WHOLE_OPERATION=1, default off): every round, on
                # every arm, constructs the estimator, fits it and consumes its outputs inside the scored clock. The
                # previous fitted device model is released before its replacement is allocated (no transient double
                # allocation). Stored cells keep their recorded scope (`call-consume` = the part-only clock before).
                whole_start = time.perf_counter()
                runner = None
                runner = build(args.lane, args.arm, lane_arrays(args.lane, B, rec), rec)
                runner.sync()
                preparation_ms = (time.perf_counter() - whole_start) * 1000.0
                t0 = time.perf_counter()
                runner.call()
                runner.sync()
                call_ms = (time.perf_counter() - t0) * 1000.0
                last = runner.outputs()
                runner.sync()
                operation_ms = (time.perf_counter() - whole_start) * 1000.0
                ms = operation_ms
                # SMALL ROWS: the rest of the scored run's calls, after the first call's outputs were taken
                # (the hash, the saved outputs and the receipt are the first call's; same bits every call).
                # Opponents and rows at or above 10 ms make one call. Each extra call is the whole operation too
                # (build, call, consume), the same clock as the first.
                n_calls = small.calls_for(ms, (runner.info or {}).get("library") == "mojolearn", "fit") if r > 0 else 1
                calls = [ms]
                small.range_open(n_calls, "fit")       # attribution profile runs only (no-op otherwise)
                for _ in range(1, n_calls):
                    t0 = time.perf_counter()
                    runner = None
                    runner = build(args.lane, args.arm, lane_arrays(args.lane, B, rec), rec)
                    runner.sync()
                    runner.call()
                    runner.sync()
                    runner.outputs()
                    runner.sync()
                    calls.append((time.perf_counter() - t0) * 1000.0)
                small.range_close()
                calls_rec = small.spread(calls) if r > 0 else None
                if calls_rec is not None:
                    ms = calls_rec["ms"]
                m = mem.stop()
                h = hashlib.sha256()
                for k in sorted(last):
                    h.update(k.encode())
                    h.update(np.ascontiguousarray(last[k]).data)
                digest = h.hexdigest()[:16]
                from bench_board_state import scored_receipt
                state_receipt = scored_receipt(last, runner) if r > 0 else None
                fitted_readback = runner.fitted_readback()
                route = _classical_route().classical_route(runner)   # after the clock; None for opponents
                # A/B LOOP MODE: the fitted model's loop region and capped parameters, after every clock of the round
                loop = None
                if plan is not None:
                    from bench_board_state import runner_model
                    loop = loop_round(plan, runner_model(runner))
            except Exception as exc:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                say({"event": "error", "stage": "round %d" % r, "error": repr(exc)})
                return 1
            say({"event": "round", "round": r, "ms": ms, "digest": digest, "mem": m, "state_receipt": state_receipt,
                 "scored_calls": calls_rec,
                 "iterations": fitted_readback["iterations"], "classical_route": route,
                 "fitted_parameters": fitted_readback["parameters"], "loop": loop,
                 "operation": {"ms": operation_ms, "preparation_ms": preparation_ms,
                               "scope": "prepare-fit-consume", "call_ms": call_ms,
                               "dataset_load_included": False,
                               "fresh_process": False, "startup_probe_preparation_excluded": True}})
        elif parts[0] == "save":
            try:
                path = parts[1]
                tmp = path + ".tmp.npz"
                np.savez(tmp, **last)
                os.replace(tmp, path)
                say({"event": "saved", "path": path, "info": runner.info})
            except Exception as exc:  # noqa: BLE001
                say({"event": "error", "stage": "save", "error": repr(exc)})
                return 1
        elif parts[0] == "quit":
            say({"event": "bye"})
            return 0
    return 0


# ---------------------------------------------------------------------------
# Quality (the conductor, float64 NumPy)
# ---------------------------------------------------------------------------

def _sqdist(A, B):
    np = _np()
    d = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d, 0.0)


def trustworthiness(X, E, k=K_TRUST, chunk=256):
    """scikit-learn's `trustworthiness(X, E, n_neighbors=k)` (euclidean), in
    row chunks: for each row, the rank (in X-space order, self excluded) of
    each of its k nearest neighbours in the embedding; the penalty is the sum
    of rank - k over ranks above k."""
    np = _np()
    X = np.asarray(X, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    n = X.shape[0]
    if k >= n / 2:
        raise ValueError("trustworthiness needs k < n / 2")
    t = 0.0
    ranks_base = np.arange(1, n + 1, dtype=np.int64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        rows = np.arange(s, e)
        dx = np.sqrt(_sqdist(X[s:e], X))
        dx[np.arange(e - s), rows] = np.inf
        ind_x = np.argsort(dx, axis=1)
        inv = np.empty((e - s, n), dtype=np.int64)
        inv[np.arange(e - s)[:, None], ind_x] = ranks_base[None, :]
        de = _sqdist(E[s:e], E)
        de[np.arange(e - s), rows] = np.inf
        nn = np.argpartition(de, k - 1, axis=1)[:, :k]
        r = np.take_along_axis(inv, nn, axis=1) - k
        t += float(r[r > 0].sum())
    return 1.0 - t * (2.0 / (n * k * (2.0 * n - 3.0 * k - 1.0)))


def adjusted_rand(a, b):
    np = _np()
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    cont = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.float64)
    np.add.at(cont, (ai, bi), 1.0)
    c2 = lambda x: (x * (x - 1.0) / 2.0).sum()  # noqa: E731
    s = c2(cont)
    sa, sb = c2(cont.sum(axis=1)), c2(cont.sum(axis=0))
    n = float(a.shape[0])
    exp = sa * sb / (n * (n - 1.0) / 2.0)
    mx = (sa + sb) / 2.0
    if mx == exp:
        return 1.0
    return float((s - exp) / (mx - exp))


def silhouette(X, labels, chunk=512):
    """Mean silhouette (euclidean), scikit-learn's definition: a sample in a
    singleton cluster scores 0. None when there are fewer than 2 clusters."""
    np = _np()
    X = np.asarray(X, dtype=np.float64)
    _, lab = np.unique(np.asarray(labels).reshape(-1), return_inverse=True)
    k = int(lab.max()) + 1
    n = X.shape[0]
    if k < 2 or k >= n:
        return None
    onehot = np.zeros((n, k))
    onehot[np.arange(n), lab] = 1.0
    counts = onehot.sum(axis=0)
    s = np.empty(n)
    for st in range(0, n, chunk):
        e = min(st + chunk, n)
        d = np.sqrt(_sqdist(X[st:e], X))
        sums = d @ onehot
        own = lab[st:e]
        own_n = counts[own]
        a = np.where(own_n > 1, sums[np.arange(e - st), own] / np.maximum(own_n - 1, 1), 0.0)
        other = sums / counts[None, :]
        other[np.arange(e - st), own] = np.inf
        b = other.min(axis=1)
        v = (b - a) / np.maximum(a, b)
        s[st:e] = np.where(own_n > 1, v, 0.0)
    return float(s.mean())


def gmm_loglik(X, weights, means, covs):
    """Per-row log-likelihood of a full-covariance mixture, float64."""
    np = _np()
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    k = means.shape[0]
    lp = np.empty((n, k))
    for j in range(k):
        L = np.linalg.cholesky(covs[j])
        z = np.linalg.solve(L, (X - means[j]).T)
        lp[:, j] = (np.log(weights[j]) - 0.5 * (d * np.log(2 * np.pi) + (z * z).sum(axis=0))
                    - np.log(np.diag(L)).sum())
    m = lp.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.exp(lp - m).sum(axis=1))


def _reg(y, p):
    np = _np()
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    res = y - p
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"r2": 1.0 - float((res * res).sum()) / ss_tot if ss_tot else None,
            "rmse": float(np.sqrt(np.mean(res * res))),
            "finite": bool(np.all(np.isfinite(p)))}


def quality(lane, D, outs):
    """Arm -> quality dict, one float64 NumPy function per lane."""
    np = _np()
    q = {}
    if lane in ("umap", "spectral-embedding"):
        for arm, o in outs.items():
            E = o["embedding"]
            q[arm] = {"trustworthiness_k15": trustworthiness(D["X"], E) if np.all(np.isfinite(E))
                      else None}
    elif lane == "gmm":
        X, Xq = D["X"], D["Xq"]
        n, d = X.shape
        for arm, o in outs.items():
            w, m, c = o["weights"], o["means"], o["covariances"]
            k = m.shape[0]
            p = k * d + k * d * (d + 1) / 2.0 + k - 1
            ll_fit = float(gmm_loglik(X, w, m, c).sum())
            q[arm] = {"mean_log_likelihood": float(gmm_loglik(Xq, w, m, c).mean()),
                      "bic": -2.0 * ll_fit + p * np.log(n), "n_iter": int(o["n_iter"][0])}
    elif lane in ("logreg", "gpc", "linearsvc", "knn-clf"):
        yq = D["yq"].astype(np.float64)
        for arm, o in outs.items():
            ent = {"accuracy": float((o["pred"] == yq).mean())}
            if "proba1" in o:
                raw = o["proba1"].astype(np.float64)
                bad = int((~np.isfinite(raw)).sum())
                # a non-finite probability is the arm's answer, counted by
                # name; a log loss over the remaining rows would not be
                # comparable, so it is left empty
                ent["nonfinite_proba_rows"] = bad
                p = np.clip(raw, 1e-15, 1 - 1e-15)
                ent["logloss"] = (float(-np.mean(yq * np.log(p) + (1 - yq) * np.log(1 - p)))
                                  if not bad else None)
            q[arm] = ent
    elif lane in ("ridge", "lasso", "elasticnet", "linearsvr", "knn-reg", "svr", "kernel-ridge"):
        for arm, o in outs.items():
            q[arm] = _reg(D["yq"], o["pred"])
    elif lane == "gpr":
        yq = D["yq"].astype(np.float64)
        for arm, o in outs.items():
            ent = _reg(yq, o["pred"])
            var = o["std"].astype(np.float64) ** 2 + GP_ALPHA
            ent["mean_log_predictive_density"] = float(np.mean(
                -0.5 * np.log(2 * np.pi * var) - (yq - o["pred"]) ** 2 / (2 * var)))
            q[arm] = ent
    elif lane == "tsvd":
        X = D["X"]
        tot_var = 0.0
        mu = X.astype(np.float64).mean(axis=0)
        fro = 0.0
        acc = {arm: [0.0, 0.0, np.zeros(o["components"].shape[0]), np.zeros(o["components"].shape[0])]
               for arm, o in outs.items()}
        n = X.shape[0]
        for s in range(0, n, 250_000):
            xb = X[s:s + 250_000].astype(np.float64)
            tot_var += float(((xb - mu) ** 2).sum())
            fro += float((xb * xb).sum())
            for arm, o in outs.items():
                V = o["components"]
                P = xb @ V.T
                R = xb - P @ V
                acc[arm][0] += float((R * R).sum())
                acc[arm][2] += P.sum(axis=0)
                acc[arm][3] += (P * P).sum(axis=0)
        for arm in outs:
            pm = acc[arm][2] / n
            pvar = acc[arm][3] / n - pm * pm
            q[arm] = {"explained_variance_ratio_sum": float(pvar.sum() * n / tot_var) if tot_var else None,
                      "relative_reconstruction_error": float(np.sqrt(acc[arm][0] / fro)) if fro else None}
    elif lane in ("spectral", "agglomerative"):
        ref = outs.get("ours")
        for arm, o in outs.items():
            lab = o["labels"]
            ent = {"n_clusters": int(np.unique(lab[lab >= 0]).shape[0]),
                   "silhouette": silhouette(D["X"], lab)}
            if ref is not None and arm != "ours" and ref["labels"].size == lab.size:
                ent["ari_vs_ours"] = adjusted_rand(ref["labels"], lab)
            q[arm] = ent
    elif lane in ("nystroem", "rbf-sampler"):
        Xc = D["Xcheck"].astype(np.float64)
        K = np.exp(-gamma_of(D) * _sqdist(Xc, Xc))
        kn = float(np.linalg.norm(K))
        for arm, o in outs.items():
            Z = o["zcheck"]
            q[arm] = {"kernel_rel_error": float(np.linalg.norm(Z @ Z.T - K)) / kn}
    elif lane in ("arima", "ets"):
        hold = D["Yhold"].astype(np.float64)
        fit = D["Yfit"].astype(np.float64)
        skip = 1 if lane == "arima" else 2 * SEASON_PERIOD
        for arm, o in outs.items():
            fc = _series_major(o["forecast"], hold.shape[0])
            ent = {"forecast_rmse": float(np.sqrt(np.mean((fc - hold) ** 2)))}
            if "insample" in o:
                ins = _series_major(o["insample"], fit.shape[0])
                err = (ins - fit)[:, skip:]
                ok = np.isfinite(err)
                ent["insample_rmse"] = float(np.sqrt(np.mean(err[ok] ** 2))) if ok.any() else None
            if lane == "arima":
                llf = o["llf"].astype(np.float64)
                n_par = ARIMA_ORDER[0] + ARIMA_ORDER[2] + 2
                ent["mean_llf"] = float(llf.mean())
                ent["mean_aic"] = float((2 * n_par - 2 * llf).mean())
            q[arm] = ent
    elif lane == "ivf":
        ctd = _load("classical_two_datasets")
        kq = ctd.quality("knn", {"index": D["index"], "queries": D["queries"]},
                         {a: {"ind": o["ind"]} for a, o in outs.items()}, {}, knn_k=IVF_K)
        for arm, ent in kq.items():
            q[arm] = {k: v for k, v in ent.items() if k != "reference"}
    return q


# ---------------------------------------------------------------------------
# race: the conductor for one (lane, dataset)
# ---------------------------------------------------------------------------

def _worker_env(arm):
    ctd = _load("classical_two_datasets")
    env = dict(os.environ)
    for k in ctd.THREAD_ENV:
        env.pop(k, None)
    ctd.apply_cpu_quota(env)
    if arm in ("ours", "ours-fast"):
        env["MOJOLEARN_NUMERIC_MODE"] = ctd.ours_arm_mode(arm)   # ours: the board's mode (fast-only board)
        if os.environ.get("MOJOLEARN_BENCH_INSTALLED", "0").strip() in ("", "0"):
            tree = os.path.join(REPO, "bindings")
            env["PYTHONPATH"] = tree + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


#: the arrays each lane's scorer reads (quality() above); lanes not named read only their outputs
_SCORER_ARRAYS = {"umap": ("X",), "spectral-embedding": ("X",), "gmm": ("X", "Xq"), "tsvd": ("X",),
                  "spectral": ("X",), "agglomerative": ("X",), "nystroem": ("Xcheck",),
                  "rbf-sampler": ("Xcheck",), "arima": ("Yhold", "Yfit"), "ets": ("Yhold", "Yfit"),
                  "ivf": ("index", "queries"), "gpr": ("yq",)}
_CLF_LANES = ("logreg", "gpc", "linearsvc", "knn-clf")
_REG_LANES = ("ridge", "lasso", "elasticnet", "linearsvr", "knn-reg", "svr", "kernel-ridge")


def scorer_preflight(RSP, lane, ds, D):
    """The scorer preflight of one wave-2 race: the arrays its scorer reads are present; on the classifier and
    regressor lanes the scorer scores the first 1,000 held-out labels as a prediction (a tiny-slice self-test)."""
    np = _np()
    pf = RSP.Preflight(lane, ds)
    keys = _SCORER_ARRAYS.get(lane, ()) + (("yq",) if lane in _CLF_LANES + _REG_LANES else ())
    pf.check("reference data", lambda: RSP.require_arrays(D, keys))
    if lane in _CLF_LANES + _REG_LANES:
        def labels():
            d = dict(D, yq=np.asarray(D["yq"])[:1000])
            return RSP.self_test(lambda outs: quality(lane, d, outs),
                                 {"preflight": {"pred": d["yq"].astype(np.float64)}},
                                 ("accuracy", "r2", "rmse"))
        pf.check("scorer self-test", labels)
    return pf.done()


def race(args):
    np = _np()
    ctd = _load("classical_two_datasets")
    lane, ds = args.lane, args.dataset
    arms = [a for a in args.arms.split(",") if a]
    _load("bench_board_probe").refuse_our_cpu_arms(arms, "bench_board_more")
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)
    block = os.path.join(args.data, "%s-%s" % (block_of(lane), ds))
    SI = _smoke_staging() if getattr(args, "params_only", False) else None
    if SI is not None:                      # smoke-fixes r14: once per smoke worker (_staged_block_inputs)
        _, rec, D = _staged_block_inputs(SI, lane, block)
    else:
        with open(block + ".json") as fh:
            rec = json.load(fh)
        with np.load(block + ".npz") as z:
            D = lane_arrays(lane, {k: z[k] for k in z.files}, rec)
    shape = shape_desc(D)
    result = {"lane": lane, "dataset": ds, "block": rec, "shape": shape, "arms": {},
              "lane_config": LANE_CONFIG[lane], "rounds_requested": args.rounds,
              "started": now_utc(), "script": "tools/bench_board_more.py",
              "commit": os.environ.get("MOJOLEARN_REPO_COMMIT", "unknown")}
    tag = "%s-%s" % (lane, ds)
    # THE SCORER PREFLIGHT (lane harness-evidence, 2026-10-14; tools/race_scorer_preflight.py): before any
    # worker starts, the arrays the scorer reads are present and it scores known data
    if not getattr(args, "params_only", False):
        RSP = _load("race_scorer_preflight")
        try:
            result["scorer_preflight"] = scorer_preflight(RSP, lane, ds, D)
        except RSP.ScorerUnavailable as exc:
            return RSP.refuse(result, arms, str(exc), os.path.join(args.out, "%s.json" % tag), "MORE")
    elif getattr(args, "scorer_preflight", False):
        # preflight smoke (2026-10-14): the same check, recorded, and the parameter probe still runs
        RSP = _load("race_scorer_preflight")
        result["scorer_preflight"] = ctd.smoke_scorer_receipt(
            RSP, lambda: scorer_preflight(RSP, lane, ds, D), lane, ds)
    workers = {}
    for arm in arms:
        py = args.ours_python if arm in ("ours", "ours-fast") else args.theirs_python
        cmd = shlex.split(py) + [os.path.abspath(__file__), "worker", "--arm", arm, "--lane", lane,
                                 "--dataset", ds, "--data", args.data, "--race-arms", ",".join(arms)]
        workers[arm] = ctd.start_worker(arm, cmd, _worker_env(arm),
                                        os.path.join(args.out, "%s-%s.log" % (tag, arm)), REPO,
                                        params_only=getattr(args, "params_only", False))
        result["arms"][arm] = {"command": cmd, "warmup_ms": None, "ms": [], "digests": [],
                               "mem": [], "status": "ok"}
    for arm, w in workers.items():
        msg = w.read(args.ready_seconds)
        if msg is None or msg.get("event") != "ready":
            w.kill("not_ready", msg)
            result["arms"][arm].update(status="not_ready", error=msg)
            print("MORE-REFUSED lane=%s dataset=%s arm=%s stage=ready detail=%s"
                  % (lane, ds, arm, json.dumps(msg)), flush=True)
            continue
        w.info = msg["info"]
        result["arms"][arm]["info"] = msg["info"]
        result["arms"][arm]["params_record"] = msg.get("params")
    # SAME SEED, SAME TUNING PARAMETERS, checked before the first timed round
    # (tools/bench_board_params.py). A refusal fails the race by name.
    if getattr(args, "params_only", False):
        return ctd.params_only_exit(result, workers, arms, lane, FAMILY,
                                    os.path.join(args.out, tag + ".params.json"))
    records = {a: result["arms"][a].get("params_record") for a in arms
               if workers[a].alive and result["arms"][a].get("params_record") is not None}
    refused = ctd.enforce_params(lane, FAMILY, records, result, "MORE")
    if refused is not None:
        for arm in arms:
            w = workers[arm]
            if w.alive:
                w.kill("params_refused", refused[:500])
                result["arms"][arm].update(status="params_refused", error=refused[:2000])
            w.log.close()
        result["finished"] = now_utc()
        out_json = os.path.join(args.out, "%s.json" % tag)
        with open(out_json + ".tmp", "w") as fh:
            json.dump(result, fh, indent=2, sort_keys=True, default=str)
        os.replace(out_json + ".tmp", out_json)
        return 3
    loop_rounds = {}        # A/B LOOP MODE: arm -> [(round, loop record)], our arms under a plan only
    for r in range(args.rounds + 1):
        live = [a for a in arms if workers[a].alive]
        if not live:
            break
        shift = r % len(live)
        for arm in live[shift:] + live[:shift]:
            w = workers[arm]
            w.send("round %d" % r)
            msg = w.read(args.warmup_seconds if r == 0 else args.round_seconds)
            if msg is None or msg.get("event") != "round":
                status = "timeout" if msg is None else "error"
                w.kill(status, msg)
                result["arms"][arm].update(status=status, error=msg, failed_round=r)
                print("MORE-REFUSED lane=%s dataset=%s arm=%s stage=round%d detail=%s"
                      % (lane, ds, arm, r, json.dumps(msg)), flush=True)
                continue
            if r == 0:
                result["arms"][arm]["warmup_ms"] = msg["ms"]
            else:
                result["arms"][arm]["ms"].append(msg["ms"])
                # SMALL ROWS (2026-11-15): the calls of the scored run and their spread (ms is their median)
                if msg.get("scored_calls") is not None:
                    result["arms"][arm].setdefault("scored_calls", []).append(dict(msg["scored_calls"], round=r))
            result["arms"][arm]["digests"].append(msg["digest"])
            if msg.get("operation") is not None:
                result["arms"][arm].setdefault("operations", []).append(dict(msg["operation"], round=r, warmup=r == 0))
            if msg.get("state_receipt") is not None:
                result["arms"][arm].setdefault("state_receipts", []).append(msg["state_receipt"])
            if r > 0:
                result["arms"][arm].setdefault("iteration_receipts", []).append(msg.get("iterations"))
                result["arms"][arm].setdefault("fitted_parameters", []).append(msg.get("fitted_parameters"))
            if msg.get("classical_route") is not None:   # the route beside the time, read outside the clock
                result["arms"][arm].setdefault("classical_routes", []).append(dict(msg["classical_route"], round=r))
            if msg.get("loop") is not None:
                loop_rounds.setdefault(arm, []).append((r, msg["loop"]))
            result["arms"][arm]["mem"].append(msg.get("mem"))
            print("MORE-ROUND lane=%s dataset=%s arm=%s round=%d ms=%.3f digest=%s%s%s"
                  % (lane, ds, arm, r, msg["ms"], msg["digest"],
                     _small_rows().line_suffix(msg.get("scored_calls")),
                     _classical_route().route_suffix(msg.get("classical_route"))), flush=True)
    for arm, rounds in loop_rounds.items():   # A/B LOOP MODE: the cell's loop record, beside iteration_receipts
        result["arms"][arm]["loop_mode"] = loop_cell(loop_plan(lane), rounds)
    outs = {}
    for arm in arms:
        w = workers[arm]
        if w.alive and len(result["arms"][arm]["ms"]) == args.rounds:
            path = os.path.join(args.work, "%s-%s.npz" % (tag, arm))
            w.send("save %s" % path)
            msg = w.read(args.round_seconds)
            if msg is not None and msg.get("event") == "saved":
                with np.load(path) as z:
                    outs[arm] = {k: z[k] for k in z.files}
                # FAIRNESS FIX (2026-10-13 audit): retain the actual scored
                # predictions/state used by the quality pass, not only hashes.
                result.setdefault("saved_outputs", {})[arm] = path
            else:
                result["arms"][arm].update(status="save_failed", error=msg)
        w.close()
    try:
        result["quality"] = quality(lane, D, outs)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        result["quality"] = {"error": repr(exc)}
    for arm in arms:
        a = result["arms"][arm]
        ok = a["status"] == "ok" and len(a["ms"]) == args.rounds
        a["median_ms"] = statistics.median(a["ms"]) if ok else None
        timed = a["digests"][1:]
        a["digest_stable"] = (len(set(timed)) == 1) if ok and len(timed) >= 2 else None
        info = a.get("info") or {}
        home = info.get("input_home") or ("device" if info.get("library") in ("cuml", "cuvs")
                                          or "upload_ms_untimed" in info else "host")
        a["span"] = {"input_home": home, "pre_clock_fit": bool(info.get("pre_clock_fit")),
                     "upload_ms_untimed": info.get("upload_ms_untimed"),
                     "inside_clock": LANE_CONFIG[lane]["timed"]}
        print("MORE lane=%s dataset=%s arm=%s status=%s median_ms=%s quality=%s"
              % (lane, ds, arm, a["status"], a["median_ms"],
                 json.dumps(result["quality"].get(arm, {}), sort_keys=True, default=str)), flush=True)
    result["finished"] = now_utc()
    out_json = os.path.join(args.out, "%s.json" % tag)
    with open(out_json + ".tmp", "w") as fh:
        json.dump(result, fh, indent=2, sort_keys=True, default=str)
    os.replace(out_json + ".tmp", out_json)
    failed = [a for a in arms if result["arms"][a]["status"] != "ok"]
    return 1 if failed and len(failed) == len(arms) else 0


def build_parser():
    p = argparse.ArgumentParser(prog="bench_board_more", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prep")
    pr.add_argument("--data", required=True)
    pr.add_argument("--lanes", default=",".join(LANE_ORDER))
    pr.add_argument("--datasets", default="taxi,istella")
    pr.add_argument("--max-rows", type=int, default=0,
                    help="SMOKE shape: cap every row count near this (0 = the lane shapes)")
    pr.add_argument("--inputs", default="datasets", choices=("datasets", "verify-fixtures"),
                    help="verify-fixtures: the release measurement smoke's blocks from the identity fixture "
                         "(tools/smoke_inputs.py); never a timed run")
    r = sub.add_parser("race")
    r.add_argument("--lane", required=True, choices=LANE_ORDER)
    r.add_argument("--dataset", required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--arms", required=True)
    # One seed, one scored run per arm by default (Andrew 2026-10-14): alpha, no noise fighting; just get measurements.
    r.add_argument("--rounds", type=int, default=1)
    r.add_argument("--out", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--ours-python", default=sys.executable)
    r.add_argument("--theirs-python", default=sys.executable)
    r.add_argument("--ready-seconds", type=float, default=1800)
    r.add_argument("--params-only", action="store_true",
                   help="construct every arm, read its parameters back, write <out>/<tag>.params.json "
                        "and stop before the warm-up (the board's opponent-store lookup)")
    r.add_argument("--scorer-preflight", action="store_true",
                   help="with --params-only: run the quality-scorer preflight first and record its receipt "
                        "(a refusal included) in the params JSON (bench_board.py --preflight-scorer)")
    r.add_argument("--warmup-seconds", type=float, default=1800)
    r.add_argument("--round-seconds", type=float, default=1800)
    w = sub.add_parser("worker")
    w.add_argument("--arm", required=True)
    w.add_argument("--lane", required=True, choices=LANE_ORDER)
    w.add_argument("--dataset", required=True)
    w.add_argument("--data", required=True)
    w.add_argument("--race-arms", default="", help="the race's arms (comma list); see ETS_INIT_FOR_CUML")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "prep":
        return prep(args)
    if args.cmd == "worker":
        return worker(args)
    if args.rounds < 1:
        raise SystemExit("--rounds must be >= 1")
    return race(args)


if __name__ == "__main__":
    sys.exit(main())
