#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Which public names the measurement board covers (static; no fit, no GPU, no driver run).

    python3 tools/measurement_coverage.py --out coverage.tsv [--boards DIR ...] [--summary] [--api]

For every public name of the C library (every estimator and function of capi/mojolearn_api.json; lane
measure-lists' --api, the only inventory since lane old-python-tools 2026-12-08 removed the old package's runtime
inventory; --api is accepted and changes nothing) it answers, from the repository and the stored boards only:

  recipe     the board lanes (bench_board.plan_races on NVIDIA and AMD, identical) that call the name, with
             the phases the lane clocks: fit (the lane's own clock) and infer (predict / transform / search
             on held-out rows, where the lane has one)
  smoke      whether every one of those recipes is in the gate smoke's plan
             (gpu_gap_campaign.selected_plan(vendor, None, smoke=True, cpu_fallback=True), the selection the old
             release gate's smoke ran)
  opponent   the planned opponent arms per vendor (nv:..., amd:...), "none" for an ours-only lane
  params_state  the stored main boards' board_pairing.params_state counts for those lanes'
             opponent cells (MATCHED / unchecked / refused), or "not raced" when no stored race exists
  action     covered | race (a planned line never raced with a parameter check) | re-race (stored pairs
             are legacy copies or refused: the gate's measure stage re-races them) | add-recipe | n/a: <why>

A name is n/a only for a reason in NOT_MEASURED or API_NOT_MEASURED (a pure getter or container, a refusal path, multi-GPU,
a CPU-only host binding the board never times, an I/O or metadata object). Everything else with no lane is
add-recipe. tools/test_measurement_coverage.py keeps both tables honest.
"""
import argparse
import collections
import fnmatch
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

VENDORS = ("nvidia", "amd")
MAIN_BOARDS = {"nvidia": "bench/results/bench_board/main-nvidia-l40s/board.json",
               "amd": "bench/results/bench_board/main-amd-mi325x/board.json"}

#: The public classes the trees / classical / classical2 drivers construct (the algos lanes name theirs in
#: bench_board_algos.LANES[lane]["ours"], the neural lanes in bench_board_neural.LANE_TEXT). Read from the
#: drivers: tools/speed_gbdt_arm.py and bench/speed/forest_speed_arm.py (trees),
#: tools/classical_two_datasets.py (classical), tools/bench_board_more.py (classical2).
DRIVER_CLASSES = {
    # (HistGradientBoosting*: scikit-learn's histogram form of the same gbdt body and builder, lane w520-s4)
    "trees/gbdt-symmetric": ("GradientBoosting", "GradientBoostingRegressor", "GradientBoostingClassifier",
                             "HistGradientBoostingRegressor", "HistGradientBoostingClassifier"),
    "trees/gbdt-symmetric-1000": ("GradientBoosting",),
    "trees/gbdt-depthwise": ("GradientBoosting",),
    "trees/gbdt-lossguide": ("GradientBoosting",),
    "trees/gbdt-rank-yetirank": ("GradientBoosting",),
    "trees/gbdt-rank-pairlogit": ("GradientBoosting",),
    "trees/gbdt-multiclass": ("GradientBoosting", "GradientBoostingClassifier"),
    "trees/gbdt-categorical": ("GradientBoosting",),
    "trees/gbdt-ordered": ("GradientBoosting",),
    "trees/rf": ("RandomForest", "RandomForestClassifier", "RandomForestRegressor"),
    "trees/et": ("ExtraTrees", "ExtraTreesClassifier", "ExtraTreesRegressor"),
    "trees/iforest": ("IsolationForest",),
    "classical/kmeans": ("KMeans",),
    "classical/pca": ("PCA",),
    "classical/ols": ("LinearRegression",),
    "classical/knn": ("NearestNeighbors",),
    "classical/kde": ("KernelDensity",),
    "classical/svc": ("SVC",),
    "classical/dbscan": ("DBSCAN",),
    "classical/hdbscan": ("HDBSCAN",),
    "classical2/umap": ("UMAP",),
    "classical2/spectral-embedding": ("SpectralEmbedding",),
    "classical2/gmm": ("GaussianMixture",),
    "classical2/logreg": ("LogisticRegression",),
    "classical2/linearsvc": ("LinearSVC",),
    "classical2/ridge": ("Ridge",),
    "classical2/lasso": ("Lasso",),
    "classical2/elasticnet": ("ElasticNet",),
    "classical2/linearsvr": ("LinearSVR",),
    "classical2/tsvd": ("TruncatedSVD",),
    "classical2/knn-clf": ("KNeighborsClassifier",),
    "classical2/knn-reg": ("KNeighborsRegressor",),
    "classical2/spectral": ("SpectralClustering",),
    "classical2/agglomerative": ("AgglomerativeClustering",),
    # the kernel is ConstantKernel(1.0) * RBF(...) + WhiteKernel(...) (tools/bench_board_more.py): `*` builds a
    # Product and `+` a Sum, the kernel objects the timed fit evaluates
    "classical2/gpr": ("GaussianProcessRegressor", "RBF", "ConstantKernel", "WhiteKernel", "Product", "Sum"),
    "classical2/gpc": ("GaussianProcessClassifier", "RBF", "ConstantKernel", "Product"),
    "classical2/svr": ("SVR",),
    "classical2/kernel-ridge": ("KernelRidge",),
    "classical2/nystroem": ("Nystroem",),
    "classical2/rbf-sampler": ("RBFSampler",),
    "classical2/arima": ("ARIMA",),
    "classical2/ets": ("ExponentialSmoothing",),
    "classical2/ivf": ("IVFIndex",),
}

#: Neural lanes whose LANE_TEXT names no constructor call (`mojolearn.X(`).
NEURAL_EXTRA = {
    "neural/sequential-predict": ("Sequential",),
    "neural/program-run": ("ops.Session", "ops.Program"),
    "neural/ops-session-step": ("ops.Session",),
}

#: Public names whose compute a lane times through another public entry (the lane, and why). The algos
#: driver's own list of such names is bench_board_algos.NOT_RACED; this table holds them by canonical name.
INDIRECT = {
    "mojolearn.ImportedProgram": (
        "neural/program-run", "returned imported program executes the same ops.Program kernels"),
    # lane old-python-tools (2026-12-08): the C library's names a lane constructs inside its timed call, or the
    # same class / the same kernel under another public name
    "mojolearn.Exchangeable": ("algos/mixedmodels-gee", "the working correlation GEE(..., cov_struct=Exchangeable())"
                                                        ".fit() evaluates inside the lane's clock"),
    "mojolearn.Binomial": ("algos/mixedmodels-mixedglm", "the family MixedGLM(..., family=Binomial()).fit() "
                                                         "evaluates inside the lane's clock"),
    "mojolearn.StochVol": ("algos/seqmc-particle-filter", "the state-space model ParticleFilter(StochVol(...))"
                                                          ".filter() propagates and weighs inside the lane's clock"),
    "mojolearn.MultivariateNormalModel": ("algos/bayes-mcmc-nuts", "the target MCMC(NUTS(MultivariateNormalModel))"
                                                                   ".run() evaluates inside the lane's clock"),
    "mojolearn.NUTS": ("algos/bayes-mcmc-nuts", "the sampler MCMC(NUTS(...)).run() runs inside the lane's clock"),
    "mojolearn.lowbit.widen_bf16": ("algos/lowbit-from-bf16", "the same entry as linalg.from_bf16 "
                                                              "(gemm/linalg_fn_entry.mojo _widen), which the lane times"),
    "mojolearn.lowbit.materialize_one": ("algos/lowbit-from-bf16", "bfloat16 bits widen by LIN_OP_FROM_BF16 (this "
                                         "lane), int8 codes by LIN_OP_DEQUANTIZE_INT8 (algos/lowbit-dequantize-int8)"),
    "mojolearn.lowbit.unpack": ("algos/lowbit-from-bf16", "materialize_one over each tensor of the dict: "
                                "LIN_OP_FROM_BF16 (this lane) or LIN_OP_DEQUANTIZE_INT8 (algos/lowbit-dequantize-int8)"),
    "mojolearn.lowbit.pack_one": ("algos/lowbit-to-bf16", "fmt 'bfloat16' is LIN_OP_TO_BF16 (this lane), fmt "
                                  "'int8' LIN_OP_QUANTIZE_INT8 (algos/lowbit-quantize-int8)"),
    "mojolearn.lowbit.pack": ("algos/lowbit-to-bf16", "pack_one over each 2-D tensor of the dict: LIN_OP_TO_BF16 "
                              "(this lane) or LIN_OP_QUANTIZE_INT8 (algos/lowbit-quantize-int8)"),
    "mojolearn.linalg.to_mxfp8": ("algos/lowbit-quantize-int8", "the same shape of work: one scale a block, one rounding an "
                                  "element, one launch (gemm/mx_device.mojo)"),
    "mojolearn.linalg.to_mxfp4": ("algos/lowbit-quantize-int8", "to_mxfp8's body with 4-bit elements"),
    "mojolearn.linalg.from_mxfp8": ("algos/lowbit-dequantize-int8", "the same shape of work: one scaled element a thread, "
                                    "one launch (gemm/mx_device.mojo)"),
    "mojolearn.linalg.from_mxfp4": ("algos/lowbit-dequantize-int8", "from_mxfp8's body with 4-bit elements"),
    "mojolearn.linalg.matmul_fp8": ("algos/lowbit-matmul-int15", "the same shape of work: a low-bit operand widened at its load into the float32 profile's product (gemm/operand_device.mojo)"),
    "mojolearn.linalg.to_fp8": ("algos/lowbit-quantize-int8", "one scale a tensor, one rounding an element (gemm/operand_device.mojo)"),
    "mojolearn.linalg.from_fp8": ("algos/lowbit-dequantize-int8", "one scaled element a thread, one launch (gemm/operand_device.mojo)"),
    "mojolearn.linalg.to_fp16": ("algos/lowbit-quantize-int8", "to_fp8's body with binary16 elements"),
    "mojolearn.linalg.to_fp4": ("algos/lowbit-quantize-int8", "to_fp8's body with 4-bit elements"),
    "mojolearn.linalg.from_fp16": ("algos/lowbit-dequantize-int8", "from_fp8's body with binary16 elements"),
    "mojolearn.linalg.from_fp4": ("algos/lowbit-dequantize-int8", "from_fp8's body with 4-bit elements"),
    "mojolearn.linalg.matmul_mxfp8": ("algos/lowbit-matmul-int15", "matmul_fp8's kernel with a scale for every 32 elements of a row (gemm/operand_device.mojo)"),
    "mojolearn.linalg.matmul_mxfp4": ("algos/lowbit-matmul-int15", "matmul_mxfp8's body with 4-bit elements"),
    "mojolearn.decomposition.sparse_encode": ("algos/sparse-coder", "the encoder SparseCoder.transform runs, raced as "
                                                      "algos/sparse-coder (bench_board_algos.NOT_RACED)"),
    "mojolearn.linalg.lu_solve": ("algos/lu-factor", "the lane times lu_factor(A) then lu_solve(., B)"),
    # lane w530-t6: scipy.linalg's triangular solve and Cholesky functions run the Cholesky estimator's kernels
    "mojolearn.linalg.cholesky": ("algos/cholesky", "the Cholesky estimator's factor (LIN_OP_CHOL_FACTOR), which "
                                  "the lane times through Cholesky(jitter=0.0).fit"),
    "mojolearn.linalg.cho_factor": ("algos/cholesky", "linalg.cholesky's factor plus SciPy's lower flag"),
    "mojolearn.linalg.cho_solve": ("algos/cholesky", "the Cholesky estimator's solve (LIN_OP_CHOL_SOLVE)"),
    "mojolearn.linalg.solve_triangular": ("algos/cholesky", "the substitution kernels of the Cholesky estimator's "
                                          "solve (cholesky/checks/trsm.mojo), one of its two stages"),
    # lane w530-t13: SciPy's inv / det and numpy's slogdet run lu_factor's route; pinv, polar and Procrustes run
    # linalg.svd's factor (norm and cond have no lane: add-recipe)
    "mojolearn.linalg.inv": ("algos/lu-factor", "lu_factor's factor (the lane's clock) and linalg.solve's solve of "
                             "the identity on it"),
    "mojolearn.linalg.norm": ("algos/svd", "the entrywise and induced norms are one fixed-order reduction; the spectral "
                              "and nuclear orders run svdvals (this lane's factor)"),
    "mojolearn.linalg.cond": ("algos/lu-factor", "the norm of the matrix times the norm of its inverse: inv's "
                              "route (lu_factor, this lane) and the norm reduction"),
    "mojolearn.linalg.det": ("algos/lu-factor", "lu_factor's factor, then the product of U's diagonal"),
    "mojolearn.linalg.slogdet": ("algos/lu-factor", "lu_factor's factor, then the signs and the log sum of U's "
                                 "diagonal"),
    # lane w754: the stages of linalg.eig, which algos/linalg-eig times (decomposition/eig_general_run.mojo, one run)
    "mojolearn.linalg.eigvals": ("algos/linalg-eig", "linalg.eig's balancing, Hessenberg reduction and QR iteration "
                                 "without the vectors"),
    "mojolearn.linalg.hessenberg": ("algos/linalg-eig", "linalg.eig's second stage, the reduction, alone"),
    "mojolearn.linalg.schur": ("algos/linalg-eig", "linalg.eig's reduction and QR iteration with the Schur vectors "
                               "kept, without the eigenvectors"),
    # lane w729: SciPy's lu, null_space and orth
    "mojolearn.linalg.lu": ("algos/lu-factor", "lu_factor's factor of a square matrix (the lane's clock), then its "
                            "words laid out as P, L and U"),
    "mojolearn.linalg.null_space": ("algos/svd", "linalg.svd's factor, then a column move and a sign pass"),
    "mojolearn.linalg.orth": ("algos/svd", "linalg.svd's thin factor, then a column move and a sign pass"),
    # lane w772: the functions of lanes w746 and w746a that run a body one of the linalg-* lanes, expm or qr times
    "mojolearn.linalg.signm": ("algos/linalg-sqrtm", "sqrtm's complex Schur form and products, with the sign's "
                               "recurrence on the triangular matrix between them"),
    "mojolearn.linalg.rsf2csf": ("algos/linalg-sqrtm", "the complex Schur form sqrtm takes, of a matrix already "
                                 "quasi-triangular, and one product"),
    "mojolearn.linalg.fractional_matrix_power": ("algos/linalg-logm", "logm's Schur form and logarithm of the "
                                                 "triangular matrix, one exponential and the products of an integer "
                                                 "power"),
    "mojolearn.linalg.cosm": ("algos/expm", "one exponential (this lane's function) of a block matrix of twice the "
                              "order"),
    "mojolearn.linalg.sinm": ("algos/expm", "cosm's one exponential, the other block of its answer"),
    "mojolearn.linalg.tanm": ("algos/expm", "cosm's one exponential, then linalg.solve's LU"),
    "mojolearn.linalg.coshm": ("algos/expm", "the exponentials of A and -A (this lane's function), then one sum"),
    "mojolearn.linalg.sinhm": ("algos/expm", "coshm's two exponentials, then one difference"),
    "mojolearn.linalg.tanhm": ("algos/expm", "coshm's two exponentials, then linalg.solve's LU"),
    "mojolearn.linalg.solve_continuous_lyapunov": ("algos/linalg-solve-sylvester", "solve_sylvester's recurrence and "
                                                   "products with one Schur form for both sides"),
    "mojolearn.linalg.solve_discrete_lyapunov": ("algos/linalg-solve-sylvester", "the continuous equation of the "
                                                 "transformed matrix (below order 10 one LU solve)"),
    "mojolearn.linalg.solve_discrete_are": ("algos/linalg-solve-continuous-are", "the same solver "
                                            "(decomposition/mateq_run.mojo me_riccati) on the discrete pencil"),
    "mojolearn.linalg.ordqz": ("algos/linalg-qz", "qz's iteration, then the exchanges that order the eigenvalues"),
    "mojolearn.linalg.qr_multiply": ("algos/qr", "linalg.qr's reflectors, then its Q times the matrix"),
    "mojolearn.linalg.rq": ("algos/qr", "linalg.qr of the matrix with its rows reversed, transposed"),
    "mojolearn.linalg.solve_circulant": ("algos/linalg-matmul-toeplitz", "matmul_toeplitz's forward and inverse real "
                                         "transforms with a quotient in place of the product"),
    "mojolearn.linalg.cholesky_banded": ("algos/linalg-solveh-banded", "solveh_banded's factor alone"),
    "mojolearn.linalg.cho_solve_banded": ("algos/linalg-solveh-banded", "solveh_banded's two substitutions alone"),
    "mojolearn.linalg.qr_insert": ("algos/linalg-qr-update", "qr_update's chain of plane rotations for a new row or "
                                   "column"),
    "mojolearn.linalg.qr_delete": ("algos/linalg-qr-update", "qr_update's chain of plane rotations for a removed row "
                                   "or column"),
    # lane w746: scipy.linalg's composed factorizations
    "mojolearn.linalg.cossin": ("algos/svd", "two of linalg.svd's factors and two QR factors of the blocks"),
    "mojolearn.linalg.subspace_angles": ("algos/svd", "two of linalg.svd's thin factors, two GEMMs and one or two "
                                         "svdvals"),
    "mojolearn.linalg.expm_cond": ("algos/svd", "svdvals of the (N^2, N^2) matrix of the derivative (this lane's "
                                   "factor) after a stack of exponentials"),
    "mojolearn.linalg.pinv": ("algos/svd", "linalg.svd's thin factor (the lane's clock), then two elementwise "
                              "passes and one GEMM"),
    "mojolearn.linalg.polar": ("algos/svd", "linalg.svd's thin factor, then two GEMMs"),
    "mojolearn.linalg.orthogonal_procrustes": ("algos/svd", "one GEMM, linalg.svd's factor of the (N, N) product, "
                                               "one GEMM and one sum"),
    "mojolearn.manifold.spectral_embedding": ("classical2/spectral-embedding",
                                              "the function form of SpectralEmbedding (cuML's "
                                              "manifold.spectral_embedding), the class the lane races"),
    "mojolearn.ExtraTreeClassifier": ("trees/et", "one tree of the ExtraTrees builder the lane times (no bootstrap)"),
    "mojolearn.ExtraTreeRegressor": ("trees/et", "one tree of the ExtraTrees builder the lane times (no bootstrap)"),
    "mojolearn.FeatureAgglomeration": ("classical2/agglomerative", "the merge tree the lane times (ward, the tree route), "
                                       "over X's columns; transform is one pass over the columns"),
    "mojolearn.KNeighborsTransformer": ("classical/knn", "NearestNeighbors' k-NN search, which the lane times, its answer "
                                        "kept as a graph (cluster/neighbors_member.mojo)"),
    "mojolearn.MiniBatchNMF": ("algos/nmf", "NMF's multiplicative update (x_decomp/nmf.mojo) over mini-batches of rows"),
    "mojolearn.PLSSVD": ("algos/pls-canonical", "the PLS lanes' centring, scaling and projection around one small "
                                                "singular value decomposition"),
    # lane w738: the steps of the two spectral biclusterings that cost are the SVD and the k-means fits
    "mojolearn.SpectralCoclustering": ("algos/svd", "one randomized or Lanczos decomposition of the scaled matrix and "
                                       "one KMeans fit of the few vectors (cluster/bicluster_run.mojo)"),
    "mojolearn.SpectralBiclustering": ("algos/svd", "one randomized or Lanczos decomposition of the normalised matrix "
                                       "and a few KMeans fits (cluster/bicluster_run.mojo)"),
    "mojolearn.NuSVC": ("classical/svc", "the SVC lane's solver with libsvm's nu pairs (svm/impl/nu_rule.mojo)"),
    "mojolearn.NuSVR": ("classical2/svr", "the SVR lane's solver with libsvm's nu pairs (svm/impl/nu_rule.mojo)"),
    "mojolearn.GraphicalLasso": ("algos/enet-cv", "the enet-cv lane's Gram coordinate descent (solver/impl/"
                                                  "cd_gram_rows.mojo), once per column of every sweep"),
    "mojolearn.GraphicalLassoCV": ("algos/enet-cv", "GraphicalLasso's solve, one problem per split at once"),
    "mojolearn.OrderedRMSE": ("trees/gbdt-ordered","a fixed GradientBoosting configuration (loss RMSE, "
                                                    "ordered boosting) of the gbdt-ordered lane's estimator"),
    # lane w740 (the other solvers of sparse.linalg have a lane each, algos/sparse-linalg-*)
    "mojolearn.sparse.linalg.eigsh": ("classical2/spectral-embedding", "the spectral family's restarted Lanczos "
                                      "iteration, SpectralEmbedding's eigenvectors inside its fit"),
    # lane w811: both run on the Krylov solvers' operations, whose cost gmres' lane times
    "mojolearn.sparse.linalg.lobpcg": ("algos/sparse-linalg-gmres", "the sparse matrix-vector product and the matrix "
                                       "products of a basis with a few vectors, the operations gmres' lane times, "
                                       "on a block of 3 k vectors an iteration (spectral/lobpcg_block.mojo)"),
    "mojolearn.sparse.linalg.funm_multiply_krylov": ("algos/sparse-linalg-gmres", "gmres' own Arnoldi step, "
                                                     "restart_every_m of them a cycle, and one small dense matrix "
                                                     "function a cycle (spectral/funm_krylov.mojo)"),
    # lane w786 (spsolve and spsolve_triangular have a lane each, algos/sparse-linalg-*)
    "mojolearn.sparse.linalg.splu": ("algos/sparse-linalg-spsolve", "spsolve's factorization, then the factors packed"),
    "mojolearn.sparse.linalg.spilu": ("algos/sparse-linalg-spsolve", "spsolve's factorization with entries dropped at "
                                      "every step, then the factors packed"),
    "mojolearn.sparse.linalg.factorized": ("algos/sparse-linalg-spsolve", "splu with its defaults"),
    "mojolearn.sparse.linalg.inv": ("algos/sparse-linalg-spsolve", "spsolve's factorization and solves with the "
                                    "identity's columns"),
    "mojolearn.sparse.linalg.splu_solve": ("algos/sparse-linalg-spsolve-triangular", "two triangular solves by levels"),
    "mojolearn.sparse.linalg.expm": ("algos/sparse-linalg-spsolve", "spsolve's factorization and solves with a matrix of "
                                     "right sides, between sparse products (a dense A: algos/expm)"),
    "mojolearn.sparse.linalg.matrix_power": ("algos/sparse-linalg-spsolve", "the sparse products of "
                                             "sparse.linalg.expm, whose solve that lane times"),
    "mojolearn.sparse.linalg.is_sptriangular": ("algos/sparse-linalg-cg", "two numbers a row and their largest: less "
                                                "than one matrix-vector product of the hundreds that lane times"),
    "mojolearn.sparse.linalg.spbandwidth": ("algos/sparse-linalg-cg", "is_sptriangular's two passes"),
    "mojolearn.sparse.linalg.norm": ("algos/sparse-linalg-cg", "one pass over the rows' entries, one matrix-vector "
                                     "product's work, of the hundreds that lane times"),
    "mojolearn.sparse.linalg.onenormest": ("algos/sparse-linalg-cg", "at most ten products of the matrix or its "
                                           "transpose with two vectors"),
    # lane w530-t7 (sparse.csgraph, SciPy's names on the bodies the library's algorithms already run)
    "mojolearn.sparse.csgraph.laplacian": ("classical2/spectral-embedding",
                                           "the graph Laplacian's one body (spectral/lap_cells.mojo), formed inside "
                                           "SpectralEmbedding's fit"),
    "mojolearn.sparse.csgraph.shortest_path": ("algos/isomap", "the one Dijkstra row (x_decomp/graph_cells.mojo "
                                               "sp_row), Isomap's geodesic distances inside its fit"),
    "mojolearn.sparse.csgraph.dijkstra": ("algos/isomap", "the one Dijkstra row (x_decomp/graph_cells.mojo sp_row), "
                                          "Isomap's geodesic distances inside its fit"),
    "mojolearn.sparse.csgraph.minimum_spanning_tree": ("classical/hdbscan",
                                                       "the hierarchy family's Boruvka solver in THE MST order, "
                                                       "HDBSCAN's spanning tree inside its fit"),
    # lane w550-a2: the univariate selectors run SelectKBest's scoring program (the select-* lanes' clock), then a
    # rule over the d scores; the model-based selectors run RFE's body or the search kind's cross-validation
    "mojolearn.SelectPercentile": ("algos/select-f-classif", "SelectKBest's scoring program (the "
                                                     "lane's clock), then the percentile rule over the d scores"),
    "mojolearn.SelectFpr": ("algos/select-f-classif", "SelectKBest's scoring program, then one "
                                              "compare of the d p-values"),
    "mojolearn.SelectFdr": ("algos/select-f-classif", "SelectKBest's scoring program, then the "
                                              "Benjamini-Hochberg step-up cut of the d p-values"),
    "mojolearn.SelectFwe": ("algos/select-f-classif", "SelectKBest's scoring program, then one "
                                              "compare of the d p-values"),
    "mojolearn.GenericUnivariateSelect": ("algos/select-f-classif", "SelectKBest's scoring program "
                                                            "with the rule its mode names"),
    "mojolearn.SelectFromModel": ("algos/rfe", "RFE's body with no elimination round: the "
                                                    "estimator's one fit and its importances (one RFE round's work)"),
    "mojolearn.RFECV": ("algos/rfe", "RFE's elimination rounds on each fold's training rows and "
                                          "the final RFE, the lane's per-round work"),
    "mojolearn.SequentialFeatureSelector": ("algos/cross-val-score",
                                                              "one cross_val_score body (the search kind over one "
                                                              "candidate) per candidate column set"),
    # lane w550-a4 (audit w550-a4a): orthogonal matching pursuit is ONE pursuit body (x_decomp/cells.mojo
    # omp_row_path), the encoder SparseCoder(transform_algorithm='omp').transform runs
    "mojolearn.OrthogonalMatchingPursuit": ("algos/sparse-coder", "the one OMP pursuit (x_decomp/cells.mojo "
                                                         "omp_row_path) per target on the centred Gram, the lane's "
                                                         "per-row encoder"),
    "mojolearn.OrthogonalMatchingPursuitCV": ("algos/sparse-coder", "the one OMP pursuit per fold to "
                                                           "max_iter atoms, then the refit: the lane's per-row encoder"),
    "mojolearn.linear_model.orthogonal_mp": ("algos/sparse-coder", "the one OMP pursuit per target, the lane's "
                                             "per-row encoder"),
    "mojolearn.linear_model.orthogonal_mp_gram": ("algos/sparse-coder", "the one OMP pursuit per target on the "
                                                  "caller's Gram, the lane's per-row encoder"),
}

# lane w803: the 56 further continuous laws of scipy.stats (src/core/contin_laws.mojo)
_FURTHER_LAWS = (
    "alpha", "anglit", "arcsine", "argus", "betaprime", "bradford", "burr", "burr12", "cosine", "crystalball", "dgamma",
    "dweibull", "erlang", "exponnorm", "fatiguelife", "foldcauchy", "foldnorm", "genexpon", "gengamma", "genhalflogistic",
    "genlogistic", "gennorm", "gibrat", "halfgennorm", "halflogistic", "hypsecant", "invweibull", "jf_skew_t", "kappa3",
    "kappa4", "kstwobign", "laplace_asymmetric", "levy", "levy_l", "loguniform", "lomax", "mielke", "moyal", "nakagami",
    "pearson3", "powerlognorm", "powernorm", "rdist", "recipinvgauss", "rel_breitwigner", "rice", "semicircular",
    "skewcauchy", "trapezoid", "truncexpon", "truncpareto", "truncweibull_min", "tukeylambda", "vonmises_line", "wald",
    "wrapcauchy")
# lane w808: the laws whose tails are an integral or a finite sum (src/core/contin_laws_integral.mojo)
_INTEGRAL_LAWS = (
    "irwinhall", "ksone", "kstwo", "landau", "norminvgauss", "geninvgauss", "genhyperbolic", "gausshyper",
    "dpareto_lognorm", "studentized_range", "levy_stable")


#: Public names the board does not time, each with its reason (fnmatch patterns over the canonical name).
#: Andrew 2026-10-22: every exposed API is measured "if appropriate"; these are the ones where it is not.
NOT_MEASURED = (
    # lane w630 (task L7): the native AnnData-compatible container read_h5ad returns and write_h5ad takes: a pure
    # container (set / get / keys / describe move or copy bytes and compute nothing); no board lane reads an .h5ad
    # file (the row named a lane, prep/reader-read-h5ad, that no board has: first loop run, 2026-12-23)
    ("mojolearn.SingleCellData", "a pure container (the AnnData-compatible fields): it computes nothing to time"),
    # lane w743 (2026-12-23): the baselines, the sample generators and the RBM
    ("mojolearn.DummyClassifier", "a baseline to compare scores with: one sort of the labels and one fill or draw a row, "
                                  "whose time no choice depends on"),
    ("mojolearn.DummyRegressor", "a baseline to compare scores with: one sum or sort of the targets and one fill, whose "
                                 "time no choice depends on"),
    ("mojolearn.RadiusNeighborsTransformer", "NearestNeighbors.radius_neighbors_graph with the constructor's "
                                             "values (one body), timed by the radius-neighbors lane"),
    ("mojolearn.BernoulliRBM", "no race recipe is written yet (lane w743, 2026-12-23: the class is new); its opponent is "
                               "scikit-learn's class of the same name"),
    ("mojolearn.datasets.*", "sample data, made before anything is timed; scikit-learn's generators draw one number after "
                             "another, another algorithm than draws by place"),
    # lane w818 (2026-12-24): scikit-learn's utils functions, tree texts, clone, settings and the column selector
    ("mojolearn.utils.*", "scikit-learn's helper functions (sums, counts, scalings and draws over one array): parts of the "
                          "estimators the board times, no workload of their own"),
    ("mojolearn.metrics.dist_to_rdist", "one square or power an element; no workload of its own"),
    ("mojolearn.metrics.rdist_to_dist", "one root or power an element; no workload of its own"),
    # (round r35, 2026-12-24: the class is served through its functions since lane w818; the row follows the names)
    ("mojolearn.metrics.dist_to_rdist", "DistanceMetric's elementwise change to the reduced distance; one formula per element"),
    ("mojolearn.metrics.rdist_to_dist", "DistanceMetric's elementwise change back from the reduced distance"),
    ("mojolearn.base.clone", "makes an unfitted estimator from another's parameters; no compute a board times"),
    ("mojolearn.tree.export_text", "a fitted tree's rules as text; no compute a board times"),
    ("mojolearn.tree.export_graphviz", "a fitted tree as DOT text; no compute a board times"),
    ("mojolearn.compose.column_selection", "picks names from a list; no compute a board times"),
    ("mojolearn.compose.column_selection", "picks names from a list; no compute a board times"),
    ("mojolearn.get_config", "answers fixed settings; no compute a board times"),
    ("mojolearn.set_config", "refuses or accepts settings; no compute a board times"),
    # lane w748 (2026-12-23): the two trees are built and searched on the GPU in a GPU library
    # (cluster/space_tree_device.mojo); what is owed is their recipe and the route rule's A/B
    ("mojolearn.KDTree", "no race recipe is written yet (lane w748, 2026-12-23: the GPU build and walk are new; the "
                         "walk-against-scan A/B that sets its route rule is docs/plans/OPEN_WORK_0.9.2.md section G)"),
    ("mojolearn.BallTree", "no race recipe is written yet (lane w748, 2026-12-23: the GPU build and walk are new; "
                           "the walk-against-scan A/B that sets its route rule is docs/plans/OPEN_WORK_0.9.2.md "
                           "section G)"),
    # (The adapters._torch_compile._Compiled row went with the retired
    # graph-capture backend, 2ce2b0d7b9; the inventory no longer lists it.)
    # multi-GPU: excluded from the board by the standing rule (Andrew 2026-09-29, COVERAGE.md)
    ("mojolearn.parallel_*", "multi-GPU (explicit devices / worker processes), excluded from the single-GPU "
                             "board (COVERAGE.md)"),
    # (the mojolearn.models.Parallel* row left, lane old-python-tools 2026-12-08: the C library serves no
    # models.Parallel* name; its multi-GPU models are top-level mojolearn.Parallel*, the row above)
    # CPU host bindings: the CPU is never timed (AGENTS.md "Measurement and fairness": our CPU is never raced or timed)
    # (the `mojolearn.*Inference` row left, lane measure-lists round 2 2026-12-08: LanguageModelInference has none of
    # the inventory's operations (logits / loss / next-token methods), so the runtime inventory lists no *Inference
    # name and the row was dead; API_NOT_MEASURED keeps its reason for --api)
    # (the `mojolearn.Host*` row left 2026-12-17: HostForest and HostGBDT were deleted; one name per feature)
    # (the `mojolearn.host_*` row left 2026-12-17 too: no public name matches it)
    # (the `mojolearn.Host*Scaler` row left 2026-12-17, lane w470: HostStandardScaler and HostMinMaxScaler were deleted)
    ("mojolearn.*.from_arrays", "makes a model from its saved arrays: loading, no fit or predict to race"),
    ("mojolearn.*.from_text", "makes a model from its text: loading, no fit or predict to race"),
    ("mojolearn.LanguageModelTrainer.for_inference*", "makes a model from trained parameters: loading, no fit "
                                                                "or predict to race"),
    # no peer library implements it
    ("mojolearn.resample.monte_carlo_integrate", "no pinned library has a plain seeded Monte Carlo integrator "
                                                 "(scipy.integrate.qmc_quad is quasi-Monte Carlo); "
                                                 "bench_board_algos.NOT_RACED"),
    ("mojolearn.ExperimentalTwoLevelFeatureFreq", "experimental one-tree depth-two helper; no peer library "
                                                  "implements it"),
    # getters, factories and metadata: no compute of their own
    ("mojolearn.model_selection.check_cv", "returns a splitter object; no compute"),
    ("mojolearn.metrics.get_scorer", "returns a scorer object; its compute is the metric lanes'"),
    ("mojolearn.metrics.get_scorer_names", "returns names; no compute"),
    # lane w550-a6: check_scoring answers get_scorer's scorer object (or None); metrics.confusion_matrix_at_thresholds,
    # metrics.metric_at_thresholds, metrics.consensus_score and calibration.calibration_curve compute (roc_curve's
    # curve stage, the bicluster Jaccard units, the grouped reduction) and no board lane times them, as none times
    # roc_curve: add-recipe, no row here
    ("mojolearn.calibration.calibration_curve", "scikit-learn's reliability curve: one grouped reduction of the metric program over a "
     "score vector; no estimator and no opponent cell on the board's terms"),
    ("mojolearn.metrics.confusion_matrix_at_thresholds", "the sorted-score counts of roc_curve (one body), timed by the "
     "roc / precision-recall metric lanes"),
    ("mojolearn.metrics.metric_at_thresholds", "the same sorted-score counts, then one metric per threshold; timed by the "
     "roc / precision-recall metric lanes"),
    ("mojolearn.metrics.consensus_score", "a Jaccard matrix of two small sets of biclusters and one assignment; "
     "model-sized, no board dataset holds biclusters"),
    ("mojolearn.metrics.check_scoring", "returns a scorer object (get_scorer's) or None; its compute is the metric "
     "lanes'"),
    # audit w550-a6a: optimize.linear_sum_assignment, SciPy's, is the assignment body consensus_score runs
    # (optimize/lsa_body.mojo, on the library's column since lane w842)
    ("mojolearn.optimize.linear_sum_assignment", "one assignment of a cost matrix; no board dataset is one"),
    # lane w730: SciPy's functions of one variable, host functions on every device (one chain of steps each:
    # optimize/scalar_fn_entry.mojo)
    *[("mojolearn.optimize." + _name, "a host function on every device (one chain of steps, each reading the last); the "
       "board times our GPU arm only") for _name in ("minimize_scalar", "root_scalar", "brentq", "bisect", "newton",
                                                     "brenth", "ridder", "toms748")],
    # its least squares (optimize/lsq_fn_entry.mojo, on the library's column)
    *[("mojolearn.optimize." + _name, "a caller's own least-squares problem; no board dataset is one")
      for _name in ("least_squares", "curve_fit", "nnls")],
    *[("mojolearn.optimize." + _name, "one update or product of a caller's own iteration, on the host; minimize's lanes time "
       "the library's") for _name in ("quasi_newton_start", "bfgs_new", "sr1_new", "bfgs_update", "sr1_update", "quasi_newton_dot",
                                      "quasi_newton_matrix", "lbfgs_inverse_product", "lbfgs_inverse_dense")],
    # lane w804: root's methods under SciPy's own names
    *[("mojolearn.optimize." + _name, "root's method of that name on the caller's saved program: no board dataset is one")
      for _name in ("broyden1", "broyden2", "anderson", "newton_krylov", "linearmixing", "diagbroyden",
                    "excitingmixing")],
    # lane w750: the table mojolearn.optimize.search.v1 (optimize/search_fn_entry.mojo)
    *[("mojolearn.optimize." + _name, "a function of the caller's (a saved program) is solved: no board dataset is one")
      for _name in ("root", "fsolve", "fixed_point", "differential_evolution", "dual_annealing", "basinhopping", "shgo",
                    "direct", "brute", "line_search", "approx_fprime", "check_grad")],
    *[("mojolearn.optimize." + _name, "SciPy's older name of minimize, minimize_scalar or least_squares: it runs that "
       "function's own body on the caller's saved program")
      for _name in ("fmin", "fmin_powell", "fmin_bfgs", "fmin_cg", "fmin_ncg", "fmin_l_bfgs_b", "fmin_tnc", "fmin_slsqp",
                    "fmin_cobyla", "fminbound", "brent", "golden", "bracket", "leastsq")],
    *[("mojolearn.optimize." + _name, "SciPy's test function of an optimizer, a few operations a variable")
      for _name in ("rosen", "rosen_der", "rosen_hess", "rosen_hess_prod")],
    *[("mojolearn.optimize." + _name, "writes a problem's limits as the array minimize takes; it computes nothing")
      for _name in ("Bounds", "LinearConstraint")],
    ("mojolearn.optimize.lsq_linear", "a bounded least-squares problem of a dense matrix, solved as one chain of steps; no "
     "board dataset is one"),
    ("mojolearn.optimize.quadratic_assignment", "matches the nodes of two graphs; no board dataset is a pair of graphs"),
    # lane w741
    ("mojolearn.integrate.solve_ivp", "an initial value problem of a saved program: no board dataset is one; its steps are "
     "the ones the pharmacometrics.simulate lanes time (pkpd/ode_bodies.mojo)"),
    ("mojolearn.optimize.minimize_robust", "minimize's SLSQP over a saved program and a few scenarios (lane w1354): no board dataset is one"),
    ("mojolearn.integrate.forward_sensitivity", "solve_ivp's integration of a saved program and its derivative (lane w1354): no board "
     "dataset is one"),
    ("mojolearn.integrate.multiple_shooting", "least squares over solve_ivp's integration of a saved program (lane S2): no board "
     "dataset is one"),
    *[("mojolearn.integrate." + _name, "the solutions of a saved program followed in a parameter, and their bifurcations (lane S18): no board "
       "dataset is one") for _name in ("continuation", "bifurcation_point")],
    ("mojolearn.integrate.solve_ivp_vjp", "the gradient of solve_ivp's integration of one large state (lane S11): no board dataset is one"),
    *[("mojolearn.pde." + _name + _way, "a simulated flow, or its gradient (lane S15): no board dataset is one")
      for _name in ("navier_stokes_2d", "navier_stokes_3d", "navier_stokes_walls", "reaction_diffusion", "darcy",
                    "finite_volume", "lattice_boltzmann") for _way in ("", "_vjp")],
    *[("mojolearn.integrate." + _name, "a model's equations read, analyzed and written as a program (lane S13): words, no dataset; the solver that "
       "takes the program is timed as itself") for _name in (
           "equation_system", "system_state", "system_parameter", "system_variable", "system_equations", "system_component", "system_connect",
           "system_structure", "system_describe", "system_compile", "system_program", "system_names", "system_jac_sparsity",
           "system_dimensions", "system_conserve", "system_conserved")],
    *[("mojolearn.integrate." + _name, "a named model's numbers handed to multiple_shooting, least_squares and sensitivity's functions, which are "
       "timed as themselves (lane w1468): no board dataset is one") for _name in (
           "system_fit", "system_fit_vjp", "system_identifiability", "system_design")],
    *[("mojolearn.integrate." + _name, "sums over the states of a saved solution, or their gradient (lane w1469): no board dataset is one")
      for _name in ("invariant_drift", "invariant_drift_vjp")],
    *[("mojolearn.integrate." + _name, "one step (or less) of solve_ivp's integration of a saved program: no board dataset "
       "is one") for _name in ("rk45_start", "rk23_start", "dop853_start", "radau_start", "bdf_start", "lsoda_start",
                               "ode_step", "ode_dense_output", "ode_dense_evaluate")],
    # lane w751
    *[("mojolearn.integrate." + _name, "an integral, a series or a boundary value problem of a saved program: no board "
       "dataset is one") for _name in ("quad", "dblquad", "tplquad", "nquad", "quad_vec", "cubature", "fixed_quad",
                                       "tanhsinh", "nsum", "qmc_quad", "solve_bvp")],
    # lane w805: a distribution given by its density
    *[("mojolearn.stats.density_" + _name, "an evaluation, an integral or a root of a saved program: no board dataset is "
       "one") for _name in ("support", "ends", "pdf", "logpdf", "cdf", "logcdf", "sf", "logsf", "ppf", "isf", "moment",
                            "mean", "var", "std", "stats", "entropy", "median", "interval", "expect", "rvs", "nnlf",
                            "fit")],
    # lane w751a
    ("mojolearn.integrate.odeint", "solve_ivp's integration under SciPy's older signature (optimize/ivp_fn_entry.mojo)"),
    ("mojolearn.interpolate.ppoly", "evaluates a piecewise polynomial, a few operations a value; no board dataset is one"),
    # lane w764
    *[("mojolearn.interpolate." + _name, "interpolation of a function's samples (interpolate/): no board dataset is one") for
      _name in ("interp1d_values", "interp","cubic_spline", "pchip_interpolator", "akima1d_interpolator", "cubic_hermite_spline",
                "pchip_interpolate", "bpoly", "ppoly_derivative", "ppoly_antiderivative", "ppoly_integrate", "ppoly_roots",
                "ppoly_from_bernstein_basis", "bpoly_from_power_basis", "ppoly_from_spline", "bspline", "splev", "splder",
                "splantider", "splint", "sproot", "spalde", "insert", "bspline_design_matrix", "make_interp_spline",
                "make_lsq_spline", "make_smoothing_spline", "splrep", "univariate_spline_fit",
                "interpolated_univariate_spline_fit", "lsq_univariate_spline_fit", "barycentric_interpolate", "krogh_interpolate",
                "lagrange", "pade", "interpn", "griddata", "nearest_nd_interpolator", "rbf_interpolator",
                # lane w779
                "bpoly_derivative", "bpoly_antiderivative", "bpoly_integrate", "piece_coefficients", "spline_coefficients",
                "linear_nd_interpolator", "clough_tocher_2d_interpolator", "linear_nd_fit", "clough_tocher_2d_fit",
                "barycentric_weights", "barycentric_derivatives", "krogh_derivatives",
                # lane w785
                "barycentric_add_xi", "ppoly_extend", "bpoly_extend", "bpoly_from_derivatives", "bspline_basis_element",
                "bspline_from_power_basis", "spline_knots", "spline_coeffs", "spline_residual")],
    *[("mojolearn." + _name, "a rule's nodes and weights: a table, no dataset") for _name in (
        "integrate.newton_cotes", "integrate.lebedev_rule", "special.roots_legendre")],
    *[("mojolearn.integrate." + _name, "a sampled integral on the trapezoid's sums (signal/integ_body.mojo); no board "
       "dataset is one") for _name in ("romb", "cumulative_simpson")],
    ("mojolearn.make_scorer", "returns a scorer object; its compute is the metric lanes'"),
    ("mojolearn.preprocessing.scale", "the function form of StandardScaler: it builds the class and calls its fit_transform (one body), "
     "timed by the class's lane"),
    ("mojolearn.preprocessing.minmax_scale", "the function form of MinMaxScaler: it builds the class and calls its fit_transform (one body), "
     "timed by the class's lane"),
    ("mojolearn.preprocessing.maxabs_scale", "the function form of MaxAbsScaler: it builds the class and calls its fit_transform (one body), "
     "timed by the class's lane"),
    ("mojolearn.preprocessing.robust_scale", "the function form of RobustScaler: it builds the class and calls its fit_transform (one body), "
     "timed by the class's lane"),
    ("mojolearn.preprocessing.normalize", "the function form of Normalizer: it builds the class and calls its fit_transform (one body), "
     "timed by the class's lane"),
    ("mojolearn.preprocessing.binarize", "the function form of Binarizer: it builds the class and calls its fit_transform (one body), "
     "timed by the class's lane"),
    ("mojolearn.preprocessing.power_transform", "the function form of PowerTransformer: it builds the class and calls its fit_transform (one body), "
     "timed by the class's lane"),
    ("mojolearn.preprocessing.quantile_transform", "the function form of QuantileTransformer: it builds the class and calls its fit_transform (one body), "
     "timed by the class's lane"),
    ("mojolearn.preprocessing.label_binarize", "the function form of LabelBinarizer: it builds the class and calls its fit_transform (one body), "
     "timed by the class's lane"),
    ("mojolearn.preprocessing.add_dummy_feature", "prepends one constant column; a copy, no kernel to time"),
    # lane w550-a1 (2026-12-22): scikit-learn's FunctionTransformer, MissingIndicator and KernelCenterer on bodies
    # other lanes time (x_prep/sc_prep.mojo THE NAMED FUNCTIONS, prep_encode_imputer_run.mojo imp_mask_stage,
    # x_decomp/kpca_native_plan.mojo kpca_fit_means / kpca_center_query)
    ("mojolearn.FunctionTransformer", "one pass of a named element function over X (mojolearn.special's or the "
     "Session's one body, memory-bound alone), timed inside the lanes of the families that use it"),
    ("mojolearn.MissingIndicator", "SimpleImputer's add_indicator columns alone (the one indicator stage), timed by "
     "the simple-imputer lane"),
    ("mojolearn.KernelCenterer", "KernelPCA's centering of its kernel alone (kpca_fit_means / kpca_center_query), "
     "timed inside the KernelPCA lanes"),
    ("mojolearn.device_plan_log", "reads and clears the placement record of earlier multi-device calls; no compute"),
    ("mojolearn.neighbors.kneighbors_graph", "the function form of the neighbors estimators' kneighbors_graph method "
     "(one body), timed by the kNN lanes"),
    ("mojolearn.neighbors.radius_neighbors_graph", "the function form of NearestNeighbors.radius_neighbors_graph "
     "(one body), timed by the radius-neighbors lane"),
    # lane w530-t16 (2026-12-20): scikit-learn's sort_graph_by_row_values on the segmented row sort
    ("mojolearn.neighbors.sort_graph_by_row_values", "the segmented row sort radius_neighbors(sort_results=True) "
     "runs (neighbors/radius_run.mojo row_values_sort_run, one body), timed by the radius-neighbors lane"),
    # lane w530-t8 (2026-12-20): the public forms of the symmetric tridiagonal eigensolver's two bodies
    ("mojolearn.linalg.eigh_tridiagonal", "the public form of the tridiagonal eigensolver's bodies "
     "(x_decomp/eigh_tridiag_cells.mojo float32, core/tridiag64.mojo float64), timed inside the lanes whose fits run "
     "them: the dense eigh's tridiagonal route (PCA, KernelPCA's dense solve), the Lanczos T solve and the "
     "multitaper estimators' DPSS tapers"),
    ("mojolearn.linalg.eigvalsh_tridiagonal", "eigh_tridiagonal with eigvals_only=True (SciPy's second name, one "
     "body), timed where eigh_tridiagonal's bodies are"),
    # audit w530-t8a (2026-12-20): scipy.linalg.eigvalsh, eigh's second name on its one body
    ("mojolearn.linalg.eigvalsh", "eigh with eigvals_only=True (SciPy's second name, one body: the kit's Jacobi), "
     "timed by the algos eigh lane"),
    # lane w746 (2026-12-23): scipy.linalg's second names on one body, and its constructors and tests
    ("mojolearn.linalg.funm", "the named functions of linalg.expm, logm, sqrtm, sinm, cosm, sinhm, coshm and tanhm "
     "(one body each), timed under their own names"),
    ("mojolearn.linalg.pinvh", "linalg.eigh's factor (the kit's Jacobi), then one elementwise pass and one GEMM, timed "
     "by the algos eigh lane"),
    ("mojolearn.linalg.eig_banded", "linalg.eigh's body on the band laid out as a full matrix, timed by the algos eigh "
     "lane"),
    ("mojolearn.linalg.eigvals_banded", "eig_banded with eigvals_only=True (SciPy's second name, one body), timed by "
     "the algos eigh lane"),
) + tuple(("mojolearn.linalg." + name, "one pass of copies or of a formula per entry (a constructor or a test of a "
           "matrix); no fit") for name in (
    "diagsvd", "block_diag", "circulant", "companion", "convolution_matrix", "dft", "fiedler", "fiedler_companion",
    "hadamard", "hankel", "helmert", "hilbert", "invhilbert", "leslie", "pascal", "invpascal", "toeplitz", "tri",
    "khatri_rao", "bandwidth", "issymmetric", "ishermitian", "cdf2rdf")) + (
    # lane w530-t9 (2026-12-20): SciPy's scipy.cluster.hierarchy on the agglomerative body
    ("mojolearn.cluster.hierarchy.linkage", "SciPy's linkage: AgglomerativeClustering's merge loop (one body, "
     "x_cluster/agglo.mojo agglo_tree), timed by the agglomerative lanes"),
    ("mojolearn.cluster.hierarchy.fcluster", "flat clusters of a given linkage matrix: n - 1 rows, a walk per leaf; "
     "no board dataset holds a linkage matrix"),
    ("mojolearn.cluster.hierarchy.cophenet", "the cophenetic distances of a given linkage matrix (one write per pair); "
     "no board dataset holds a linkage matrix"),
    ("mojolearn.cluster.hierarchy.leaves_list", "the leaf order of a given linkage matrix (a walk per leaf); no board "
     "dataset holds a linkage matrix"),
    ("mojolearn.cluster.hierarchy.inconsistent", "the inconsistency statistics of a given linkage matrix (a bounded "
     "walk per merge); no board dataset holds a linkage matrix"),
    # lane w780 (2026-12-23): the rest of cluster.hierarchy, cluster.vq, sparse.csgraph and spatial
    ("mojolearn.cluster.hierarchy.optimal_leaf_ordering", "the order of a given linkage matrix's leaves; no board "
     "dataset holds a linkage matrix"),
    ("mojolearn.cluster.hierarchy.cut_tree", "the cuts of a given linkage matrix (a walk per leaf and cut); no board "
     "dataset holds a linkage matrix"),
    *[("mojolearn." + _name, "what an interpolator or a transform object calls: the function form's own body")
      for _name in ("interpolate.floater_hormann_weights", "interpolate.floater_hormann_interpolate",
                    "interpolate.make_splrep", "interpolate.rbf", "signal.czt_apply", "signal.czt_apply_points",
                    "signal.zoom_fft_apply", "signal.zoom_fft_apply_points")],
    # lane w806 (2026-12-23): scipy.interpolate's knots, curves, surfaces, tensor products and AAA
    *[("mojolearn.interpolate." + _name, "a spline or a rational function of the caller's few data, or what such an object "
       "calls; no board dataset is one")
      for _name in ("generate_knots", "make_splprep", "splprep", "bisplrep", "bisplev", "smooth_bivariate_spline_fit",
                    "lsq_bivariate_spline_fit", "rect_bivariate_spline_fit", "bivariate_spline_evaluate",
                    "bivariate_spline_derivative", "bivariate_spline_integral", "bivariate_spline_residual",
                    "bivariate_spline_knots", "bivariate_spline_coeffs", "smooth_sphere_bivariate_spline_fit",
                    "lsq_sphere_bivariate_spline_fit", "rect_sphere_bivariate_spline_fit",
                    "sphere_bivariate_spline_evaluate", "sphere_bivariate_spline_residual", "ndbspline_fit", "ndbspline",
                    "ndbspline_derivative", "ndbspline_design_matrix", "ndppoly_fit", "ndppoly", "ndppoly_derivative",
                    "ndppoly_antiderivative", "ndppoly_integrate", "ndppoly_integrate_1d", "aaa_fit", "aaa_evaluate",
                    "aaa_poles", "aaa_residues", "aaa_roots", "aaa_clean_up", "approximate_taylor_polynomial")],
    # lane w813
    *[("mojolearn.signal." + _name, "a window's or a system's own few numbers in float64; no signal to time")
      for _name in ("short_time_fft", "stft_from_dual", "stft_from_window", "stft_from_win_equals_dual", "stft_scaled",
                    "stft_p_max", "stft_k_max", "stft_p_num", "stft_upper_border_begin", "stft_p_range", "stft_t",
                    "stft_nearest_k_p", "stft_extent", "system_series", "system_parallel", "system_difference",
                    "system_scaled", "system_scaled_output", "system_divided", "system_offset", "system_offset_less",
                    "system_offset_from", "system_negated")],
    *[("mojolearn.signal." + _name, "ShortTimeFFT's transforms: the FFT pass of signal.stft and istft over other slices; "
       "no board dataset holds such a call") for _name in ("short_time_stft", "short_time_spectrogram", "short_time_istft")],
    *[("mojolearn.integrate." + _name, "solve_ivp's integration of a saved program from one time to another, or the few "
       "numbers it is made with: no board dataset is one")
      for _name in ("ode_solution_evaluate", "ode_solution_ends", "ode_new", "ode_integrator", "ode_initial_value",
                    "ode_f_params", "ode_jac_params", "ode_integrate", "ode_solout", "ode_successful",
                    "ode_return_code")],
    *[("mojolearn.signal.system_" + _name, "what a system class calls: the bodies of lsim, impulse, step, freqresp, bode and "
       "the forms' changes") for _name in ("states", "discrete_states", "tf", "output", "impulse", "step", "freqresp", "bode",
                                           "to_tf", "to_zpk", "to_ss", "tf_to_discrete", "zpk_to_discrete",
                                           "ss_to_discrete")],
    *[("mojolearn.sparse.linalg.laplacian_nd_" + _name, "a grid's matrix or its spectrum from a formula, on the host; no "
       "board dataset is a grid") for _name in ("apply", "toarray", "tosparse", "eigenvalues", "eigenvectors")],
    ("mojolearn.linalg.matrix_balance","a few sweeps of powers of 2 over one matrix; no fit"),
    # lane w804 (2026-12-23): the forms and trees of scipy.sparse.csgraph
    *[("mojolearn.sparse.csgraph." + _name, "a graph's form changed or one walk over it on the host; no board dataset asks "
       "for one")
      for _name in ("breadth_first_tree", "depth_first_tree", "reconstruct_path", "construct_dist_matrix",
                    "csgraph_from_dense", "csgraph_to_dense", "csgraph_from_masked", "csgraph_masked_from_dense",
                    "csgraph_to_masked", "maximum_bipartite_matching", "structural_rank", "yen")],
    # lane w804 (2026-12-23): scipy.spatial's point functions and distance checks
    *[("mojolearn.spatial." + _name, "one pass over a few points or distances in float64; no board dataset holds such a call")
      for _name in ("minkowski_distance_p", "minkowski_distance", "geometric_slerp", "distance.directed_hausdorff",
                    "distance.is_valid_dm", "distance.is_valid_y", "distance.num_obs_dm", "distance.num_obs_y")],
    # lane w804 (2026-12-23): the rest of scipy.signal
    *[("mojolearn.signal." + _name, "a filter's own few numbers in float64, or one count or choice; no signal to time")
      for _name in ("iirnotch", "iirpeak", "iircomb", "gammatone", "findfreqs", "band_stop_obj", "abcd_normalize",
                    "choose_conv_method", "czt_points", "firwin_2d")],
    *[("mojolearn.signal." + _name, "one chain a line, or one formula a point; no board dataset holds such a call")
      for _name in ("gauss_spline", "vectorstrength", "cspline1d", "cspline1d_eval", "qspline1d", "qspline1d_eval",
                    "cspline2d", "qspline2d", "spline_filter", "symiirorder1", "symiirorder2", "whittaker_henderson",
                    "dfreqresp", "dbode", "find_peaks_cwt", "place_poles", "closest_STFT_dual_window")],
    # lane w804 (2026-12-23): the rest of scipy.cluster.hierarchy
    *[("mojolearn.cluster.hierarchy." + _name, "linkage with its method word fixed (one body), timed by the agglomerative "
       "lanes") for _name in ("single", "complete", "average", "weighted", "centroid", "median", "ward")],
    ("mojolearn.cluster.hierarchy.fclusterdata", "linkage then fcluster (their bodies), timed by the agglomerative lanes"),
    *[("mojolearn.cluster.hierarchy." + _name, "one walk over a given linkage matrix; no board dataset holds one")
      for _name in ("leaders", "maxdists", "maxinconsts", "maxRstat", "is_valid_linkage", "is_valid_im", "is_monotonic",
                    "is_isomorphic", "correspond", "num_obs_linkage", "from_mlab_linkage", "to_mlab_linkage", "to_tree",
                    "dendrogram")],
    ("mojolearn.cluster.vq.whiten", "one pass per column (StandardScaler's work without its shift)"),
    ("mojolearn.cluster.vq.vq", "one labelling pass of k-means, timed inside the kmeans lanes' fits"),
    ("mojolearn.cluster.vq.kmeans", "SciPy's stopping rule over the k-means lanes' labelling and sums"),
    ("mojolearn.cluster.vq.kmeans2", "a given number of the k-means lanes' steps"),
    *[("mojolearn.sparse.csgraph." + _name, "a graph routine; no board dataset holds a graph with " + _why)
      for _name, _why in (("bellman_ford", "negative weights"), ("floyd_warshall", "dense weights"),
                          ("johnson", "negative weights"), ("breadth_first_order", "a start node"),
                          ("depth_first_order", "a start node"), ("reverse_cuthill_mckee", "a matrix to reorder"),
                          ("maximum_flow", "capacities"), ("min_weight_full_bipartite_matching", "two sides"))],
    *[("mojolearn.spatial.distance." + _name, "one distance of two vectors: cdist's cell once; no array of pairs to time")
      for _name in ("euclidean", "sqeuclidean", "cityblock", "chebyshev", "minkowski", "cosine", "correlation",
                    "canberra", "braycurtis", "jensenshannon", "seuclidean", "mahalanobis", "hamming", "jaccard", "dice",
                    "rogerstanimoto", "russellrao", "sokalsneath", "yule")],
    ("mojolearn.spatial.distance_matrix", "cdist(metric='minkowski') under SciPy's older name (one body)"),
    ("mojolearn.spatial.procrustes", "two standardizations around linalg.orthogonal_procrustes' steps, on small sets"),
    *[("mojolearn.spatial." + _name, "an exact hull; no board dataset asks for one")
      for _name in ("ConvexHull", "Delaunay", "Voronoi", "HalfspaceIntersection", "SphericalVoronoi", "tsearch")],
    # round r35 (2026-12-24): the tree queries and the rectangle of scipy.spatial
    *[("mojolearn.spatial.kdtree_" + _name, "a query of scipy.spatial's k-d tree; the board times neighbor searches "
       "through the neighbors estimators, and no board dataset asks for the tree's own calls")
      for _name in ("count_neighbors", "query", "query_ball_point", "query_ball_tree", "query_pairs",
                    "sparse_distance_matrix")],
    *[("mojolearn.spatial." + _name, "a few numbers from one or two boxes; no array to time")
      for _name in ("rectangle", "rectangle_max_distance_point", "rectangle_max_distance_rectangle",
                    "rectangle_min_distance_point", "rectangle_min_distance_rectangle", "rectangle_split",
                    "rectangle_volume")],
    # lane w752 (2026-12-23): scipy.fft's other names around the one FFT pass
    *[("mojolearn.fft." + _name, "the library's FFT pass (timed by the fft lanes) between two elementwise steps")
      for _name in ("dct", "idct", "dst", "idst", "dctn", "idctn", "dstn", "idstn", "fht", "ifht", "hfft2", "hfftn",
                    "ihfft2", "ihfftn")],
    *[("mojolearn.fft." + _name, "one number from a few integers or one formula; no array to time")
      for _name in ("fhtoffset", "next_fast_len", "prev_fast_len")],
    # lane w752 (2026-12-23): scipy.signal's filter designs and forms
    *[("mojolearn.signal." + _name, "a filter's own few numbers in float64 on the host (a design or a change of form); "
       "no signal, no array to time")
      for _name in ("iirfilter", "ellip", "bessel", "iirdesign", "buttord", "cheb1ord", "cheb2ord", "ellipord", "buttap",
                    "cheb1ap", "cheb2ap", "ellipap", "besselap", "bilinear", "lp2lp", "lp2hp", "lp2bp", "lp2bs",
                    "bilinear_zpk", "lp2lp_zpk", "lp2hp_zpk", "lp2bp_zpk", "lp2bs_zpk", "kaiserord", "kaiser_beta",
                    "kaiser_atten", "firwin2", "firls", "remez", "tf2zpk", "tf2sos", "sos2zpk", "tf2ss", "ss2tf",
                    "zpk2ss", "ss2zpk", "normalize", "residue", "residuez", "invres", "invresz", "unique_roots",
                    "lfiltic")],
    # lane w752 (2026-12-23): scipy.signal's responses, 2-D convolutions, smoothers and waveforms
    *[("mojolearn.signal." + _name, "one sum over a window, or one formula, per element (one thread each); no board "
       "dataset holds such a call")
      for _name in ("freqz", "freqz_sos", "sosfreqz", "freqz_zpk", "freqs", "freqs_zpk", "group_delay", "convolve2d",
                    "correlate2d", "correlation_lags", "order_filter", "medfilt", "medfilt2d", "savgol_coeffs",
                    "savgol_filter", "chirp", "gausspulse", "sawtooth", "square", "sweep_poly")],
    # lane w752b (2026-12-23): scipy.signal's functions of a spectrum, peaks, linear systems, windows and sequences
    *[("mojolearn.signal." + _name, "the library's FFT pass (timed by the fft lanes) between elementwise steps, or the "
       "signal family's own timed programs in sequence; no board dataset holds such a call")
      for _name in ("fftconvolve", "oaconvolve", "hilbert", "hilbert2", "envelope", "resample", "czt", "zoom_fft",
                    "decimate", "coherence")],
    *[("mojolearn.signal." + _name, "one short walk or one sum per element (one thread each); no board dataset holds "
       "such a call")
      for _name in ("deconvolve", "sepfir2d", "find_peaks", "peak_prominences", "peak_widths", "argrelextrema",
                    "argrelmin", "argrelmax", "wiener", "max_len_seq", "lsim", "impulse", "step", "dlsim", "dimpulse",
                    "dstep", "freqresp", "bode")],
    *[("mojolearn.signal." + _name, "a design's or a request's own few numbers; no signal, no array to time")
      for _name in ("minimum_phase", "check_COLA", "check_NOLA", "unit_impulse", "cont2discrete")],
    *[("mojolearn.signal.windows." + _name, "one formula a point of a window, a design's few numbers")
      for _name in ("boxcar", "triang", "parzen", "bohman", "blackman", "nuttall", "blackmanharris", "flattop",
                    "bartlett", "hann", "barthann", "hamming", "cosine", "kaiser", "gaussian", "general_gaussian",
                    "tukey", "exponential", "lanczos", "general_hamming", "general_cosine", "taylor", "chebwin",
                    "kaiser_bessel_derived")],
    # lane w530-t1 (2026-12-20): the special functions of core/schema/functions/special.json, scipy.special's ufuncs.
    # A standalone call is one scalar formula per element (memory-bound, no algorithm to race); the one body of each
    # runs, timed, inside the lanes of the families that use it (the statistics tests' tails, GaussianProcessClassifier,
    # BayesianGaussianMixture, KernelDensity, PCA(n_components='mle'), the GLMM, QuantileTransformer, Platt scaling,
    # the survival models)
    *[("mojolearn.special." + _name, "an elementwise special function (scipy.special's ufunc): one scalar formula "
       "per element, memory-bound alone; its one body is timed inside the lanes of the families that use it")
      for _name in ("erf", "erfc", "ndtr", "ndtri", "gammaln", "digamma", "psi", "expit", "logit", "log_expit",
                    "log1p", "expm1", "xlogy", "xlog1py", "entr", "rel_entr", "softplus", "i0",
                    # lane w530-t19: the zeta body is timed inside the tape's digamma backward (its trigamma)
                    "zeta", "polygamma")],
    # lane w744: the elementwise functions of core/schema/functions/special_elementwise.json and
    # special_elementwise_bessel.json
    *[("mojolearn.special." + _name, "an elementwise special function (scipy.special's): one scalar evaluation, or a "
       "bounded series or fraction, per element; no algorithm to race")
      for _name in ("gamma", "loggamma", "rgamma", "gammasgn", "beta", "betaln", "poch", "multigammaln", "binom",
                    "comb", "perm", "factorial", "factorial2", "factorialk", "erfinv", "erfcinv", "erfcx", "erfi",
                    "dawsn", "wofz", "voigt_profile", "fresnel", "kl_div", "huber", "pseudo_huber", "cbrt", "exp2",
                    "exp10", "cosm1", "powm1", "sinc", "exprel", "sindg", "cosdg", "tandg", "cotdg", "radian", "agm",
                    "expi", "exp1", "expn", "shichi", "sici", "spence", "jv", "jve", "jn", "yv", "yve", "yn", "iv",
                    "ive", "kv", "kve", "kn", "j0", "j1", "y0", "y1", "i0e", "i1", "i1e", "k0", "k1", "k0e", "k1e",
                    # lane w766: special_elliptic.json, special_orthogonal.json, special_hypergeometric.json
                    "ellipk", "ellipkm1", "ellipkinc", "ellipe", "ellipeinc", "ellipj", "elliprc", "elliprd",
                    "elliprf", "elliprg", "elliprj", "eval_legendre", "eval_sh_legendre", "eval_chebyt",
                    "eval_chebyc", "eval_sh_chebyt", "eval_chebyu", "eval_chebys", "eval_sh_chebyu", "eval_jacobi",
                    "eval_sh_jacobi", "eval_gegenbauer", "eval_laguerre", "eval_genlaguerre", "eval_hermite",
                    "eval_hermitenorm", "hyp0f1", "hyp1f1", "hyp2f1", "hyperu", "roots_jacobi", "roots_gegenbauer",
                    "roots_genlaguerre", "roots_laguerre", "roots_hermite", "roots_hermitenorm", "roots_chebyt",
                    "roots_chebyu",
                    # and special_bessel_more.json, special_distribution.json, special_legendre.json
                    "jvp", "yvp", "ivp", "kvp", "hankel1", "hankel1e", "hankel2", "hankel2e", "h1vp", "h2vp",
                    "spherical_jn", "spherical_yn", "spherical_in", "spherical_kn", "airy", "airye", "struve",
                    "modstruve", "jn_zeros", "jnp_zeros", "yn_zeros", "ynp_zeros", "jnyn_zeros", "y0_zeros",
                    "y1_zeros", "y1p_zeros", "ai_zeros", "bi_zeros", "bdtr", "bdtrc", "bdtri", "nbdtr", "nbdtrc",
                    "nbdtri", "pdtr", "pdtrc", "pdtri", "kolmogorov", "kolmogi", "smirnov", "smirnovi", "owens_t",
                    "boxcox", "boxcox1p", "inv_boxcox", "inv_boxcox1p", "zetac", "wrightomega", "lambertw",
                    "bernoulli", "euler", "lpmv", "legendre_p", "legendre_p_all", "assoc_legendre_p",
                    "assoc_legendre_p_all", "sph_legendre_p", "sph_legendre_p_all", "sph_harm_y", "sph_harm_y_all",
                    # lane w766a: special_kelvin.json, special_wave.json
                    "lqn", "ber", "bei", "ker", "kei", "berp", "beip", "kerp", "keip", "kelvin", "itj0y0", "it2j0y0",
                    "iti0k0", "it2i0k0", "itstruve0", "it2struve0", "itmodstruve0", "besselpoly", "jnjnp_zeros",
                    "stirling2", "mathieu_a", "mathieu_b", "mathieu_cem", "mathieu_sem", "pro_cv", "obl_cv",
                    "pro_ang1", "obl_ang1", "pro_rad1", "obl_rad1", "pbdv", "pbvv", "pbwa",
                    # lane w792: special_more.json
                    "log_ndtr", "mathieu_modcem1", "mathieu_modsem1", "mathieu_modcem2", "mathieu_modsem2", "pro_rad2",
                    "obl_rad2", "pro_ang1_cv", "obl_ang1_cv", "pro_rad1_cv", "obl_rad1_cv", "pro_rad2_cv", "obl_rad2_cv",
                    "pro_cv_seq", "obl_cv_seq", "mathieu_even_coef", "mathieu_odd_coef", "modfresnelp", "modfresnelm",
                    "itairy", "ber_zeros", "bei_zeros", "ker_zeros", "kei_zeros", "berp_zeros", "beip_zeros", "kerp_zeros",
                    "keip_zeros", "kelvin_zeros", "erf_zeros", "fresnelc_zeros", "fresnels_zeros", "fresnel_zeros",
                    "roots_chebyc", "roots_chebys", "roots_sh_legendre", "roots_sh_chebyt", "roots_sh_chebyu",
                    "roots_sh_jacobi", "assoc_laguerre", "diric", "tklmbda", "lmbda", "riccati_jn", "riccati_yn",
                    "pbdv_seq", "pbvv_seq", "pbdn_seq", "lqmn", "ellip_harm", "ellip_harm_2", "ellip_normal",
                    "round",
                    "bdtrik", "bdtrin", "btdtria", "btdtrib", "fdtridfd", "nbdtrik", "nbdtrin",
                    "stdtridf", "gdtrib", "pdtrik", "chdtriv", "chndtr", "chndtrix", "chndtridf", "chndtrinc", "nctdtr",
                    "nctdtrit", "nctdtridf", "nctdtrinc", "ncfdtr", "ncfdtri", "ncfdtridfn", "ncfdtridfd", "ncfdtrinc",
                    "nrdtrimn", "nrdtrisd", "ndtri_exp", "gdtria", "gdtrix", "wright_bessel", "log_wright_bessel")],
    # lane w530-t2 (2026-12-20): the distribution tails of core/schema/functions/special_tails.json and the six
    # distributions' methods of stats_<distribution>.json, on the one tail body core/tails_d64.mojo; a standalone call
    # is one scalar evaluation per element (no algorithm to race); the body is timed inside the statistics tests,
    # feature selection, bioequivalence, npde, the AFT survival models and MinCovDet, whose p-values and factors it is
    *[("mojolearn.special." + _name, "an elementwise distribution tail (scipy.special's ufunc) on the one tail body "
       "(core/tails_d64.mojo), timed inside the lanes whose p-values it computes")
      for _name in ("betainc", "betaincc", "betaincinv", "betainccinv", "gammainc", "gammaincc", "gammaincinv",
                    "gammainccinv", "stdtr", "stdtrit", "chdtr", "chdtrc", "chdtri", "fdtr", "fdtrc", "fdtri", "gdtr",
                    "gdtrc")],
    *[("mojolearn.stats." + _dist + "." + _method, "an elementwise distribution function (scipy.stats' "
       "rv_continuous method) on the one tail body (core/tails_d64.mojo), timed inside the lanes whose p-values it "
       "computes")
      for _dist in ("norm", "t", "chi2", "f", "beta", "gamma")
      # (audit w656a: logcdf and logsf, the same body's log tails)
      for _method in ("cdf", "sf", "ppf", "isf", "pdf", "logpdf", "logcdf", "logsf")],
    # lane w705b: the same distributions' summaries (core/stats_dist_eval.mojo), closed forms of a few parameters
    *[("mojolearn.stats." + _dist + "." + _method, "a distribution's summary (scipy.stats' rv_continuous method): one "
       "closed form (rvs: one uniform and one quantile) per element, no algorithm to race")
      for _dist in ("norm", "t", "chi2", "f", "beta", "gamma")
      for _method in ("mean", "var", "std", "median", "support", "interval", "stats", "moment", "entropy", "expect",
                      "rvs")],
    # lane w731: the discrete distributions (core/discrete_d64.mojo) on the same tail and summary tables
    *[("mojolearn.stats." + _dist + "." + _method, "a discrete distribution's function (scipy.stats' rv_discrete "
       "method): one scalar evaluation per element on the tail bodies of core/tails_d64.mojo, no algorithm to race")
      for _dist in ("binom", "bernoulli", "poisson", "geom", "nbinom", "hypergeom", "randint",
                    # lane w803
                    "betabinom", "betanbinom", "boltzmann", "dlaplace", "logser", "nhypergeom", "planck", "skellam",
                    "yulesimon", "zipf", "zipfian",
                    # lane w808
                    "poisson_binom", "nchypergeom_fisher", "nchypergeom_wallenius")
      for _method in ("pmf", "logpmf", "cdf", "sf", "ppf", "mean", "var", "std", "stats")],
    # lane w745: the further continuous distributions (core/contin_d64.mojo, core/contin_moments.mojo), the same tables
    *[("mojolearn.stats." + _dist + "." + _method, "a continuous distribution's function (scipy.stats' rv_continuous "
       "method): one scalar evaluation per element, no algorithm to race")
      for _dist in ("expon", "lognorm", "uniform", "weibull_min", "weibull_max", "cauchy", "logistic", "laplace",
                    "gumbel_r", "gumbel_l", "genextreme", "pareto", "genpareto", "rayleigh", "invgamma", "invgauss",
                    "halfnorm", "halfcauchy", "truncnorm", "triang", "powerlaw", "loggamma", "fisk", "maxwell", "chi",
                    "exponweib", "exponpow", "gompertz", "loglaplace", "vonmises", "nct", "ncx2", "ncf", "skewnorm",
                    "johnsonsu", "johnsonsb") + _FURTHER_LAWS + _INTEGRAL_LAWS
      for _method in ("cdf", "sf", "ppf", "isf", "pdf", "logpdf", "logcdf", "logsf", "mean", "var", "std", "median",
                      "support", "interval", "stats", "moment", "entropy", "expect", "rvs")],
    # lane w805: the functions behind scipy.stats' distribution objects (core/dist_law_entry.mojo)
    *[("mojolearn.stats." + _name, "a method of a distribution made of another (scipy.stats' new infrastructure): the base "
       "distribution's scalar evaluations and a line of arithmetic per element, no algorithm to race")
      for _name in tuple("distribution_" + _m for _m in (
          "pdf", "logpdf", "pmf", "logpmf", "cdf", "logcdf", "ccdf", "logccdf", "icdf", "ilogcdf", "iccdf", "ilogccdf", "mode",
          "median", "mean", "variance", "standard_deviation", "skewness", "kurtosis", "moment", "entropy", "logentropy",
          "support", "sample", "stats", "interval", "expect", "rvs", "add", "subtract", "subtract_from", "multiply", "divide",
          "divide_into", "negative", "power", "power_of")) + (
          "normal_distribution", "uniform_distribution", "logistic_distribution", "binomial_distribution", "make_distribution",
          "mixture_distribution", "histogram_distribution", "discrete_distribution", "truncate", "order_statistic", "abs",
          "exp", "log", "censored_data", "right_censored", "left_censored", "interval_censored", "num_censored")],
    *[("mojolearn.stats." + _dist + "." + _method, "a fit of two to four parameters to one sample, or its log likelihood "
       "(x_prep/stats_fit_entry.mojo): a sort and a few dozen sums over the sample; no board dataset is one sample")
      for _dist in ("norm", "t", "chi2", "f", "beta", "gamma", "expon", "lognorm", "uniform", "weibull_min",
                    "weibull_max", "cauchy", "logistic", "laplace", "gumbel_r", "gumbel_l", "genextreme", "pareto",
                    "genpareto", "rayleigh", "invgamma", "invgauss", "halfnorm", "halfcauchy", "truncnorm", "triang",
                    "powerlaw", "loggamma", "fisk", "maxwell", "chi", "exponweib", "exponpow", "gompertz", "loglaplace",
                    "vonmises", "nct", "ncx2", "ncf", "skewnorm", "johnsonsu", "johnsonsb") + _FURTHER_LAWS + _INTEGRAL_LAWS
      for _method in ("fit", "nnlf")],
    # lane w530-t5 (2026-12-20): the plain-array forms of core/lse_line.mojo, the one body of log-sum-exp and softmax
    ("mojolearn.special.logsumexp", "the plain-array form of the one log-sum-exp body (core/lse_line.mojo), timed "
     "inside the lanes whose fits call it: GaussianMixture's E-step, the Session's logsumexp and cross-entropy rows"),
    ("mojolearn.special.softmax", "the plain-array form of the one softmax body (core/lse_line.mojo), timed inside "
     "the lanes whose calls run it: the classifiers' predict_proba rows, attention and the Session's softmax"),
    ("mojolearn.special.log_softmax", "the plain-array form of the one log-softmax body (core/lse_line.mojo), timed "
     "inside the lanes whose calls run it: the neighbors' predict_log_proba rows and the Session's log_softmax"),
    # lane w530-t15 (2026-12-20): scipy.signal / scipy.integrate names on the signal family's bodies
    ("mojolearn.signal.detrend", "the public form of the trend body welch, periodogram, csd, spectrogram and stft "
     "run on every segment (signal/sig_body.mojo trend_*), timed inside the spectral lanes"),
    ("mojolearn.signal.convolve", "the N-d convolution body (signal/sig_body.mojo conv_point, cwt's term) and the FFT "
     "family's passes; no board dataset is a convolution"),
    ("mojolearn.signal.correlate", "convolve's body with the kernel reversed (one body); no board dataset is a "
     "correlation"),
    ("mojolearn.signal.zpk2tf", "a filter-design conversion: a polynomial of a few dozen roots, no data loop to time"),
    ("mojolearn.signal.zpk2sos", "a filter-design conversion: the pairing butter / cheby1 / cheby2 run for output='sos', "
     "a few dozen roots"),
    ("mojolearn.signal.sos2tf", "a filter-design conversion: a product of a few second-order sections"),
    ("mojolearn.integrate.trapezoid", "the trapezoid body and sum metrics.auc runs (core/trapezoid_body.mojo), timed by "
     "the auc lanes"),
    ("mojolearn.integrate.cumulative_trapezoid", "the trapezoid body's running sums (one body with trapezoid); no board "
     "dataset is a sampled integral"),
    ("mojolearn.integrate.simpson", "Simpson panels on the trapezoid's sum (signal/integ_body.mojo); no board dataset "
     "is a sampled integral"),
    ("mojolearn.utils.graph.single_source_shortest_path_length", "scikit-learn's graph utility (sklearn.utils.graph, "
     "no estimator of its own): the breadth-first levels of one source, the same entry and arcs as "
     "sparse.csgraph.dijkstra(unweighted=True, indices=source), whose arcs the isomap lane times; one level pass per "
     "depth, no opponent cell on the board's terms (lane w530-t7)"),
    # lane w550-a17: scikit-learn's text feature extraction and hashers (family TEXT_FEATURES): host string work by
    # nature (analysis, vocabulary, hashing) on the tokenizer's code; the board holds no text dataset to time them on
    ("mojolearn.CountVectorizer", "text analysis and counting on the host's cores (strings); "
     "no board dataset is a text corpus (lane w550-a17)"),
    ("mojolearn.TfidfVectorizer", "CountVectorizer's counts then TfidfTransformer's body; no "
     "board dataset is a text corpus (lane w550-a17)"),
    ("mojolearn.HashingVectorizer", "text analysis and MurmurHash3 columns on the host's cores, "
     "then the Normalizer's row body; no board dataset is a text corpus (lane w550-a17)"),
    ("mojolearn.TfidfTransformer", "one pass over a count matrix's stored values (idf, the row "
     "norms: the Normalizer's body); no board dataset is a count matrix of documents (lane w550-a17)"),
    ("mojolearn.FeatureHasher", "string features hashed on the host (MurmurHash3); no board dataset "
     "is a list of feature mappings (lane w550-a17)"),
    ("mojolearn.DictVectorizer", "feature mappings to columns on the host (strings); no board "
     "dataset is a list of feature mappings (lane w550-a17)"),
    ("mojolearn.feature_extraction.text.strip_accents_unicode", "one string's NFKD and mark removal; no compute a "
     "board times (lane w550-a17)"),
    ("mojolearn.feature_extraction.text.strip_accents_ascii", "one string's NFKD and ASCII filter; no compute a board "
     "times (lane w550-a17)"),
    ("mojolearn.feature_extraction.text.strip_tags", "one string's tag scan; no compute a board times "
     "(lane w550-a17)"),
    ("mojolearn.PatchExtractor", "a gather of image patches; no board dataset is a batch of images to cut (lane w742)"),
    ("mojolearn.feature_extraction.image.extract_patches_2d", "PatchExtractor's gather for one image (lane w742)"),
    ("mojolearn.feature_extraction.image.reconstruct_from_patches_2d", "an average of overlapping patches, a pixel a "
     "thread; no board dataset is a set of patches (lane w742)"),
    ("mojolearn.feature_extraction.image.img_to_graph", "one pass over an image's pixels; no board dataset is an image "
     "graph (lane w742)"),
    ("mojolearn.feature_extraction.image.grid_to_graph", "one pass over a grid's pixels, no data read (lane w742)"),
    # lane w753 (2026-12-23): core/schema/functions/ndimage_filters.json, ndimage_fourier.json, ndimage_geometry.json,
    # ndimage_binary.json, ndimage_distance.json (mojolearn.ndimage.functions.v1)
    *[("mojolearn.ndimage." + _name, "a window filter, one thread an output element; no board dataset is an image to "
       "filter (lane w753)")
      for _name in ("correlate1d", "convolve1d", "correlate", "convolve", "gaussian_filter1d", "gaussian_filter",
                    "uniform_filter1d", "uniform_filter", "prewitt", "sobel", "laplace", "gaussian_laplace",
                    "generic_gradient_magnitude", "gaussian_gradient_magnitude", "minimum_filter1d",
                    "maximum_filter1d", "minimum_filter", "maximum_filter", "rank_filter", "median_filter",
                    "percentile_filter", "grey_erosion", "grey_dilation", "grey_opening", "grey_closing",
                    "morphological_gradient", "morphological_laplace", "white_tophat", "black_tophat")],
    *[("mojolearn.ndimage." + _name, "one factor an element of a transform (the transforms are timed by the fft lanes; "
       "lane w753)")
      for _name in ("fourier_gaussian", "fourier_uniform", "fourier_ellipsoid", "fourier_shift")],
    *[("mojolearn.ndimage." + _name, "zoom's and map_coordinates' prefilter and gather (timed by the image-zoom and "
       "image-map-coordinates lanes) at other coordinates (lane w753)") for _name in ("shift", "rotate")],
    *[("mojolearn.ndimage." + _name, "binary_erosion's and binary_dilation's passes (timed by their medimg lanes; lane "
       "w753)") for _name in ("binary_hit_or_miss", "binary_propagation")],
    *[("mojolearn.ndimage." + _name, "a structuring element of a few elements, not a data array (lane w753)")
      for _name in ("generate_binary_structure", "iterate_structure")],
    *[("mojolearn.ndimage." + _name, "one pass an axis over whole lines, the surface distances' transform (timed by the "
       "medimg surface lanes; lane w753)")
      for _name in ("distance_transform_edt", "distance_transform_cdt", "distance_transform_bf")],
    *[("mojolearn.ndimage." + _name, "one radix sort of the labels (timed by the rankdata lane) and one fold of the "
       "ordered elements; no board dataset is a labelled image (lane w753)")
      for _name in ("sum_labels", "mean", "variance", "standard_deviation", "minimum", "maximum", "extrema",
                    "minimum_position", "maximum_position", "median", "center_of_mass", "histogram")],
    *[("mojolearn.ndimage." + _name, "one pass or one sort of a labelled array; no board dataset is a labelled image "
       "(lane w753a)") for _name in ("find_objects", "value_indices", "watershed_ift")],
    *[("mojolearn.ndimage." + _name, "a program of the caller's over windows, lines, places or labels: its cost is the "
       "program's own, and no board dataset is one (lane w864)")
      for _name in ("generic_filter", "generic_filter1d", "vectorized_filter", "generic_laplace",
                    "geometric_transform", "labeled_comprehension")],
    ("mojolearn.utils.murmurhash3_32", "one integer hash of one key; no compute a board times (lane w550-a17)"),
    ("mojolearn.model_selection.default_folds", "returns fold row indices; no model compute"),
    ("mojolearn.model_selection.split_descriptor", "returns a split description; no compute"),
    ("mojolearn.training.accumulation_is_aligned", "a boolean check of two sizes; no compute"),
    # (`mojolearn.runtime_report`, `check`, `vendor`, `gpu_arch` and `numeric_mode` are C-library names since lane
    # old-python-tools 2026-12-08: their n/a rows are in API_NOT_MEASURED)
    ("mojolearn.ensemble.catboost_auto_learning_rate", "a scalar formula of the row count; no array compute"),
    ("mojolearn.models.plan_for", "returns an import plan record; no compute"),
    ("mojolearn.import_model", "one-time model import (parse and weight load, disk-bound); the imported "
                               "program's compute is ops.Program, timed by neural/program-run"),
    # lane measure-lists-1 (2026-11-30): the 0.9.0 names the board does not time; every other 0.9.0 family has an
    # own-arm lane in tools/bench_board_families.py
    ("mojolearn.KaplanMeierFitter", "a sort and blocked scans over the unique times (lane gpu-owed: on the GPU "
                                    "too); no pinned GPU peer to race"),
    ("mojolearn.logrank_test", "runs on the CPU only ('gpu' raises ValueError); the board never times a CPU route"),
    ("mojolearn.multivariate_logrank_test", "runs on the CPU only ('gpu' raises ValueError); the board never times "
                                            "a CPU route"),
    ("mojolearn.stats.false_discovery_control", "a float64 correction, a sort and one pass per set (lane gpu-owed: on "
                                                "the GPU too); no pinned GPU peer to race"),
    ("mojolearn.stats.multipletests", "a float64 correction, a sort and one pass (lane gpu-owed: on the GPU too); no "
                                      "pinned GPU peer to race"),
    # lane w530-t14 (2026-12-22): scipy.stats' measures (core/schema/functions/stats.json, mojolearn.stats.measures.v1),
    # each on a body the library's own code runs and its lanes time
    ("mojolearn.stats.pearsonr", "r_regression's Pearson body (x_prep/stats.mojo pearson_take / pearson_r) over the "
     "blocked column statistics, timed by the feature-selection lanes; the beta-distribution p-value is one scalar "
     "tail per test"),
    ("mojolearn.stats.pearsonr_confidence_interval", "a scalar formula over one pearsonr result's fields; with a "
     "BootstrapMethod stats.bootstrap's own operation"),
    ("mojolearn.stats.spearmanr", "the ranks are rankdata's body (timed by the rankdata lane) and the doubled-rank sums "
     "IsotonicRegression's (x_linear/spearman.mojo), one pass per variable pair"),
    ("mojolearn.stats.kendalltau", "THE RANK of x and y and two merge sorts on the merge path (n log n, the "
     "discordant pairs counted per chunk); no pinned GPU peer to race (SciPy's is a CPU merge count)"),
    ("mojolearn.stats.f_oneway", "f_classif's ANOVA body (x_prep/stats.mojo anova_between / anova_f) over the blocked "
     "column statistics of each group, timed by the feature-selection lanes"),
    ("mojolearn.stats.chi2_contingency", "a contingency table's margins and cells (the categories of a few variables, "
     "not a data matrix); its cell is chi2's body, timed by the feature-selection lanes"),
    ("mojolearn.stats.describe", "the blocked column statistics (the scalers' body, timed by the preprocessing "
     "lanes) and one more blocked pass for the third and fourth moments"),
    ("mojolearn.stats.sem", "the blocked column statistics (the scalers' body, timed by the preprocessing lanes) and "
     "one scalar per column"),
    ("mojolearn.stats.iqr", "numpy's quantile family's order statistics (x_prep/order_quantile.mojo, timed with "
     "RobustScaler's and the plain-array quantile lanes) and one subtraction per line"),
    ("mojolearn.stats.zscore", "StandardScaler's statistics and affine body, timed by the preprocessing lanes"),
    # lane w765 (2026-12-23): core/schema/functions/stats_summary.json (mojolearn.stats.summary.v1)
    *[("mojolearn.stats." + _name, "one or two passes of sums over the data and one scalar finish per slice; no pinned "
       "GPU peer to race")
      for _name in ("gmean", "hmean", "pmean", "tmean", "tvar", "tstd", "tsem", "tmin", "tmax", "moment", "skew",
                    "kurtosis", "variation", "gstd", "kstat", "kstatvar", "circmean", "circvar", "circstd", "gzscore",
                    "zmap", "directional_stats")],
    *[("mojolearn.stats." + _name, "one sort of the data (timed by the rankdata lane) and one pass over the sorted "
       "values; no pinned GPU peer to race")
      for _name in ("mode", "trim_mean", "trimboth", "trim1", "median_abs_deviation")],
    # lane w765 (2026-12-23): core/schema/functions/stats_pairs.json and stats_contingency.json (mojolearn.stats.pairs.v1)
    *[("mojolearn.stats." + _name, "one or two passes of sums over the data and one scalar finish per test; no pinned GPU "
       "peer to race")
      for _name in ("ttest_ind_from_stats", "quantile_test", "linregress", "pointbiserialr")],
    *[("mojolearn.stats." + _name, "sorts and exact ranks (timed by the rankdata lane) and one pass of sums; no pinned GPU "
       "peer to race")
      for _name in ("median_test", "brunnermunzel", "mood", "ansari", "theilslopes", "siegelslopes")],
    *[("mojolearn.stats.contingency." + _name, "chi2_contingency's run over one small table of counts, not a data matrix")
      for _name in ("expected_freq", "association")],
    # lane w765 (2026-12-23): core/schema/functions/stats_shares.json (mojolearn.stats.shares.v1)
    *[("mojolearn.stats." + _name, "two passes of sums over the data and one scalar finish per slice; no pinned GPU peer to "
       "race")
      for _name in ("chisquare", "power_divergence", "combine_pvalues", "entropy")],
    *[("mojolearn.stats." + _name, "one sort of the data (timed by the rankdata lane) and one pass over the sorted values; "
       "no pinned GPU peer to race")
      for _name in ("differential_entropy", "wasserstein_distance", "energy_distance", "percentileofscore", "tiecorrect")],
    # lane w765b (2026-12-23): core/schema/functions/stats_ranks.json (mojolearn.stats.ranks.v1)
    *[("mojolearn.stats." + _name, "sorts and exact ranks (timed by the rankdata lane) and one pass of sums; no pinned GPU "
       "peer to race")
      for _name in ("page_trend_test", "weightedtau", "chatterjeexi", "quantile_test_confidence_interval",
                    "contingency.crosstab")],
    *[("mojolearn.stats." + _name, "sums over one small table of counts, not a data matrix")
      for _name in ("somersd", "contingency.margins")],
    # lane w765b (2026-12-23): core/schema/functions/stats_goodness.json (mojolearn.stats.goodness.v1)
    *[("mojolearn.stats." + _name, "sorts and exact ranks (timed by the rankdata lane) and one pass of sums, or a small "
       "exact null; no pinned GPU peer to race")
      for _name in ("cramervonmises", "cramervonmises_2samp", "anderson_ksamp", "epps_singleton_2samp",
                    "goodness_of_fit")],
    # lane w765b (2026-12-23): core/schema/functions/stats_multiple.json (mojolearn.stats.multiple.v1)
    *[("mojolearn.stats." + _name, "two passes of sums over the samples and a fixed quadrature per comparison, not a data "
       "matrix; no pinned GPU peer to race")
      for _name in ("tukey_hsd", "dunnett", "tukey_hsd_confidence_interval", "dunnett_confidence_interval")],
    # lane w765b (2026-12-23): core/schema/functions/stats_bins.json (mojolearn.stats.bins.v1)
    *[("mojolearn.stats." + _name, "sorts (timed by the rankdata lane) and one or two passes of sums over the sorted "
       "values; no pinned GPU peer to race")
      for _name in ("scoreatpercentile", "cumfreq", "relfreq", "ecdf", "ecdf_evaluate", "ecdf_confidence_interval",
                    "binned_statistic", "binned_statistic_2d", "binned_statistic_dd")],
    # lane w765b (2026-12-23): core/schema/functions/stats_shares.json (mojolearn.stats.shares.v1)
    ("mojolearn.stats.wasserstein_distance_nd", "one small linear program on linprog's dual simplex body (timed by the "
     "linprog lane); no pinned GPU peer to race"),
    # lane w765b (2026-12-23): core/schema/functions/stats_qmc.json (mojolearn.stats.qmc.functions.v1)
    *[("mojolearn.stats.qmc." + _name, "a map of the sample or one parallel sum over its pairs of points; no pinned GPU "
       "peer to race")
      for _name in ("scale", "discrepancy", "update_discrepancy", "geometric_discrepancy")],
    # lane w805 (2026-12-23): a covariance given by a factor (mojolearn.stats.covariance.v1)
    *[("mojolearn.stats.covariance_" + _name, "a map of the points by one small matrix, or that matrix taken as given; not a "
       "data matrix; no pinned GPU peer to race")
      for _name in ("from_diagonal", "from_precision", "from_cholesky", "from_eigendecomposition", "whiten", "colorize",
                    "matrix", "log_pdet", "rank", "shape")],
    # lane w765b (2026-12-23): the distributions of vectors (mojolearn.stats.vectors.v1)
    *[("mojolearn.stats." + _name + "." + _method, "a closed form a point, a draw by inversion or a fixed quadrature of "
       "the distribution's few parameters, not a data matrix; no pinned GPU peer to race")
      for _name, _methods in (
          ("multivariate_normal", ("pdf", "logpdf", "cdf", "rvs", "entropy")),
          ("multivariate_t", ("pdf", "logpdf", "cdf", "rvs", "entropy")),
          ("dirichlet", ("pdf", "logpdf", "rvs", "entropy", "mean", "var", "cov")),
          ("multinomial", ("pmf", "logpmf", "rvs", "entropy", "mean", "cov")),
          ("dirichlet_multinomial", ("pmf", "logpmf", "mean", "var", "cov")),
          ("multivariate_hypergeom", ("pmf", "logpmf", "rvs", "mean", "var", "cov")),
          ("vonmises_fisher", ("pdf", "logpdf", "rvs", "entropy", "fit")),  # audit w769
          ("uniform_direction", ("rvs",)),  # lane w808
          # (the distributions of matrices, mojolearn.stats.matrices.v1)
          ("matrix_normal", ("pdf", "logpdf", "rvs", "entropy")),
          ("matrix_t", ("pdf", "logpdf", "rvs")),  # lane w810, with the next two
          ("normal_inverse_gamma", ("pdf", "logpdf", "mean", "var", "rvs")),
          ("random_table", ("pmf", "logpmf", "mean", "rvs")),
          ("wishart", ("pdf", "logpdf", "mode", "rvs", "entropy", "mean", "var")),
          ("invwishart", ("pdf", "logpdf", "mode", "rvs", "entropy", "mean", "var")),
          ("ortho_group", ("rvs",)), ("special_ortho_group", ("rvs",)), ("unitary_group", ("rvs",)),
          ("random_correlation", ("rvs",)))
      for _method in _methods],
    # lane w803 (2026-12-23): core/schema/functions/stats_transforms.json (mojolearn.stats.transforms.v1)
    *[("mojolearn.stats." + _name, "one sort and some rounds of sums over one sample; no board dataset is one sample, no "
       "pinned GPU peer to race")
      for _name in ("boxcox", "boxcox_llf", "boxcox_normmax", "boxcox_normplot", "yeojohnson", "yeojohnson_llf",
                    "yeojohnson_normmax", "yeojohnson_normplot", "probplot", "ppcc_max", "ppcc_plot", "lmoment",
                    "expectile", "obrientransform", "sigmaclip", "poisson_means_test", "logrank", "bayes_mvs",
                    "mvsdist")],
    # lane w810 (2026-12-23): core/schema/functions/stats_nulls.json (mojolearn.stats.nulls.v1)
    *[("mojolearn.stats." + _name, "sorts of samples, or a named statistic over drawn or rearranged samples (the resample "
       "family's timed form is bootstrap); no board dataset is one sample, no pinned GPU peer to race")
      for _name in ("quantile", "estimated_cdf", "spearmanrho", "bws_test", "monte_carlo_test", "power",
                    "multiscale_graphcorr", "fit", "fit_nllf")],
    # lane w1241 (2026-12-31): core/schema/functions/stats_mstats.json (mojolearn.stats.mstats.v1)
    ("mojolearn.stats.mstats.*", "the body of the statistic of mojolearn.stats, or one sort and some sums, after one pass that "
                                 "reads a mask; no board dataset has a mask, no pinned GPU peer to race"),
    # core/schema/functions/stats_kde.json (mojolearn.stats.kde.v1)
    ("mojolearn.stats.gaussian_kde_*", "the pairwise kernel sum KernelDensity's lane times, or a number of one density"),
    ("mojolearn.stats.sobol_indices", "a few sums over a function's values; no board dataset is one"),
    ("mojolearn.stats.sobol_indices_bootstrap", "the same sums over resampled values; no board dataset is one"),
    *[("mojolearn.stats.contingency." + _name, "the ratio of one table of four counts, or its interval: no array to race")
      for _name in ("relative_risk", "relative_risk_confidence_interval", "odds_ratio", "odds_ratio_confidence_interval")],
    # lane w731 (2026-12-23): core/schema/functions/stats_tests.json (mojolearn.stats.ktests.v1)
    *[("mojolearn.stats." + _name, "the one sort's ranks (rankdata's body, timed by the rankdata lane) and one pass of "
       "sums; no pinned GPU peer to race")
      for _name in ("kruskal", "friedmanchisquare", "fligner")],
    *[("mojolearn.stats." + _name, "the blocked column statistics f_oneway takes (timed by the feature-selection "
       "lanes) and one scalar finish per test; no pinned GPU peer to race")
      for _name in ("alexandergovern", "levene", "bartlett", "normaltest", "skewtest", "kurtosistest", "jarque_bera")],
    *[("mojolearn.stats." + _name, "one sort of the sample (timed by the rankdata lane) and one pass of a "
       "distribution function's scalar body; no pinned GPU peer to race")
      for _name in ("ks_1samp", "kstest", "shapiro", "anderson")],
    *[("mojolearn.stats." + _name, "an exact test of one small table or count, not a data matrix; no array to race")
      for _name in ("fisher_exact", "barnard_exact", "boschloo_exact", "binomtest", "binomtest_proportion_ci")],
    ("mojolearn.select_features_by_iv", "a model-sized read of a fitted binning's d totals (one thread per "
                                        "feature); no array compute"),
    ("mojolearn.digest", "a digest of the caller's arrays (a hashing helper of the verification tooling); not a race"),
    ("mojolearn.random_projection.johnson_lindenstrauss_min_dim", "a closed-form bound on a few scalars; no array compute"),
    # lane w520-s3: scikit-learn's function forms; each runs its estimator's one body, which that estimator's lane times
    ("mojolearn.cluster.affinity_propagation", "scikit-learn's function form of AffinityPropagation: one run of that estimator's body, timed by its lane"),
    ("mojolearn.cluster.cluster_optics_dbscan", "scikit-learn's function form of OPTICS (its DBSCAN extraction): one run of that estimator's body, timed by its lane"),
    ("mojolearn.cluster.cluster_optics_xi", "scikit-learn's function form of OPTICS (its xi extraction): one run of that estimator's body, timed by its lane"),
    ("mojolearn.cluster.compute_optics_graph", "scikit-learn's function form of OPTICS (its reachability graph): one run of that estimator's body, timed by its lane"),
    ("mojolearn.cluster.dbscan", "scikit-learn's function form of DBSCAN: one run of that estimator's body, timed by its lane"),
    ("mojolearn.cluster.estimate_bandwidth", "scikit-learn's function form of MeanShift (its bandwidth estimate): one run of that estimator's body, timed by its lane"),
    ("mojolearn.cluster.get_bin_seeds", "scikit-learn's function form of MeanShift (its bin seeding): one run of that estimator's body, timed by its lane"),
    ("mojolearn.cluster.k_means", "scikit-learn's function form of KMeans: one run of that estimator's body, timed by its lane"),
    ("mojolearn.cluster.kmeans_plusplus", "scikit-learn's function form of KMeans (its seeding): one run of that estimator's body, timed by its lane"),
    ("mojolearn.cluster.linkage_tree", "scikit-learn's function form of AgglomerativeClustering (its merge tree): one run of that estimator's body, timed by its lane"),
    ("mojolearn.cluster.mean_shift", "scikit-learn's function form of MeanShift: one run of that estimator's body, timed by its lane"),
    ("mojolearn.cluster.spectral_clustering", "scikit-learn's function form of SpectralClustering: one run of that estimator's body, timed by its lane"),
    ("mojolearn.cluster.ward_tree", "scikit-learn's function form of AgglomerativeClustering (ward): one run of that estimator's body, timed by its lane"),
    ("mojolearn.covariance.fast_mcd", "scikit-learn's function form of MinCovDet: one run of that estimator's body, timed by its lane"),
    ("mojolearn.covariance.graphical_lasso", "scikit-learn's function form of GraphicalLasso: one run of that estimator's body"),
    ("mojolearn.decomposition.dict_learning", "scikit-learn's function form of DictionaryLearning: one run of that estimator's body, timed by its lane"),
    ("mojolearn.decomposition.dict_learning_online", "scikit-learn's function form of MiniBatchDictionaryLearning: one run of that estimator's body, timed by its lane"),
    ("mojolearn.decomposition.fastica", "scikit-learn's function form of FastICA: one run of that estimator's body, timed by its lane"),
    ("mojolearn.decomposition.non_negative_factorization", "scikit-learn's function form of NMF: one run of that estimator's body, timed by its lane"),
    ("mojolearn.manifold.locally_linear_embedding", "scikit-learn's function form of LocallyLinearEmbedding: one run of that estimator's body, timed by its lane"),
    ("mojolearn.manifold.smacof", "scikit-learn's function form of MDS: one run of that estimator's body, timed by its lane"),
    # lane w550-a3: scikit-learn's linear-model, isotonic and svm functions; each runs a body a timed estimator runs
    ("mojolearn.linear_model.ridge_regression", "scikit-learn's function form of Ridge: one run of that estimator's body, timed by its lane"),
    ("mojolearn.linear_model.lars_path", "the LARS path Lars and LassoLars fit with (x_linear/lars.mojo lars_fit), timed by their lanes"),
    ("mojolearn.linear_model.lars_path_gram", "the LARS path of Lars from given statistics: the path step of Lars' lane, no row pass of its own"),
    ("mojolearn.linear_model.lasso_path", "the warm-started coordinate-descent path LassoCV runs on each fold (x_linear/cd.mojo), timed by its lane"),
    ("mojolearn.linear_model.enet_path", "the warm-started coordinate-descent path ElasticNetCV runs on each fold (x_linear/cd.mojo), timed by its lane"),
    ("mojolearn.isotonic.isotonic_regression", "scikit-learn's function form of IsotonicRegression: one run of that estimator's body, timed by its lane"),
    # lane w641 (SciPy alignment, T1): SciPy's name for the same body
    ("mojolearn.optimize.isotonic_regression", "SciPy's function form (scipy.optimize.isotonic_regression) on IsotonicRegression's body, timed by that estimator's lane"),
    ("mojolearn.isotonic.check_increasing", "the exact Spearman sign and rank sums IsotonicRegression(increasing='auto') takes (one radix sort and block folds); a bool, no peer races it"),
    ("mojolearn.svm.l1_min_c", "a closed-form bound: one coded X'y pass (x_linear/path_sums.mojo), the decision's row cost; a scalar, no array result to race"),
    ("mojolearn.LarsCV", "a composition of timed bodies: one Lars path per split and the refit (Lars' lane), the residue sums of each step (x_linear/path_sums.mojo: the linear decision every regressor lane times)"),
    ("mojolearn.LassoLarsCV", "a composition of timed bodies: one LassoLars path per split and the refit (LassoLars' lane), the residue sums of each step"),
    ("mojolearn.LassoLarsIC", "a composition of timed bodies: one LassoLars path (LassoLars' lane), the residue sums of each step and Ridge's solve at alpha 0 (RidgeCV's lane)"),
    ("mojolearn.RidgeClassifierCV", "a composition of timed bodies: one RidgeClassifier request over the alpha grid with RidgeCV's leave-one-out (RidgeCV's lane) or RidgeClassifier's fit per split and alpha (RidgeClassifier's lane), then RidgeClassifier's fit"),
    # lane w530-t3 (audit w530-t3a): the pairwise distance functions (spatial.json, metrics_pairwise*.json); their
    # arithmetic is the one distance body the timed estimator lanes run
    ("mojolearn.spatial.distance.cdist", "SciPy's cdist on the one pairwise distance body (distance_cells.mojo), "
     "timed inside the k-NN, KDE and OPTICS lanes that run that body"),
    ("mojolearn.spatial.distance.pdist", "SciPy's pdist on the one pairwise distance body, timed inside the "
     "k-NN, KDE and OPTICS lanes that run that body"),
    ("mojolearn.spatial.distance.squareform", "moves the words of a condensed vector or a square matrix; no arithmetic"),
    ("mojolearn.metrics.pairwise_distances*", "scikit-learn's pairwise_distances family (the argmin and chunked "
     "forms too) on the one pairwise distance body, timed inside the k-NN, KDE and OPTICS lanes that run that body"),
    ("mojolearn.metrics.euclidean_distances", "the euclidean metric of the one pairwise distance body, timed inside "
     "the k-NN lanes"),
    ("mojolearn.metrics.nan_euclidean_distances", "the nan-euclidean metric of the one distance body, timed inside "
     "KNNImputer's lane"),
    ("mojolearn.metrics.pairwise.*_distances", "scikit-learn's manhattan, cosine and haversine distances and its "
     "paired distances (lane w530-t4) on the one pairwise distance body, timed inside the k-NN lanes that run those "
     "metrics"),
    # lane w530-t4: scikit-learn's pairwise kernels (metrics_pairwise.json pairwise_kernels, metrics_pairwise_named.json);
    # their arithmetic is the one pairwise kernel body the timed kernel-estimator lanes run
    ("mojolearn.metrics.pairwise_kernels", "scikit-learn's pairwise_kernels on the one pairwise kernel body "
     "(kernel_methods/kernel_cells.mojo), timed inside the SVC, KernelRidge and Nystroem lanes that run that body"),
    ("mojolearn.metrics.pairwise.*_kernel", "scikit-learn's linear, polynomial, sigmoid, rbf, laplacian, chi2 and "
     "additive chi2 kernels on the one pairwise kernel body, timed inside the SVC, KernelRidge and Nystroem lanes"),
    ("mojolearn.metrics.pairwise.cosine_similarity", "the cosine similarity of the one distance body (the cosine "
     "distances' fold and quotient), timed inside the KernelRidge cosine and k-NN cosine lanes"),
    # lane w550-a4: the LinearExt family. RANSACRegressor and TheilSenRegressor have their lanes (algos/ransac,
    # algos/theil-sen), the OMP names are INDIRECT (algos/sparse-coder, audit w550-a4a). The multi-task classes
    # need a dataset of several targets, which the board does not hold
    ("mojolearn.MultiTask*", "fits several targets together; every board dataset has one target, which "
     "scikit-learn's multi-task classes refuse, so no race with the same settings exists (lane w550-a4)"),
)


#: --api (lane measure-lists, 2026-12-08): the C library's public names (capi/mojolearn_api.json estimators and
#: functions) the board does not time, beyond NOT_MEASURED. Kept apart from NOT_MEASURED when the old 418-name
#: runtime inventory still existed; since lane old-python-tools (2026-12-08) both tables are over the C library's
#: names and every row of both must match at least one of them (test_not_measured_and_indirect_rows_are_live).
API_NOT_MEASURED = (
    ("mojolearn.*StepLR", "learning-rate schedule: host lr_at calls, call overhead and not a race (Andrew "
                         "2026-11-17; race_fairness.lane_class rule 1c)"),
    ("mojolearn.*ExponentialLR", "learning-rate schedule: call overhead, not a race (Andrew 2026-11-17)"),
    ("mojolearn.*OneCycleLR", "learning-rate schedule: call overhead, not a race (Andrew 2026-11-17)"),
    # (the `mojolearn.*Inference` row left 2026-12-17: LanguageModelInference was deleted; one name per feature)
    ("mojolearn.verification.*", "the verify functions (the module verification): a testing tool, never product work "
     "to time"),
    ("mojolearn.conformance_*", "the cross-language conformance tooling; no compute"),
    ("mojolearn.check_verdict", "a verdict getter of the check tooling; no compute"),
    ("mojolearn.resident_*", "the caller-held device scope's open / close / stats: handles, no compute of their own; "
                             "its effect shows in the estimators' rows run inside a scope"),
    ("mojolearn.array_astype", "a host dtype conversion of an Array; the board never times a CPU route (AGENTS.md)"),
    # lane w682a: torch.nn.init's functions (core/schema/functions/nn_init.json, training/nn_init_run.mojo)
    ("mojolearn.nn.init.*", "parameter initialisation, once per tensor before training: one draw of the Generator's "
     "stream (the body Generator.uniform / normal runs), a fill, or one small QR; no algorithm to race"),
    ("mojolearn.array_reduce", "a host reduction of an Array (min / max / sum / argmax); the board never times a "
                               "CPU route (AGENTS.md)"),
    # lane w530-t20 (2026-12-22): numpy's plain-array order statistics and running sums, the plain-array forms of the
    # bodies the estimators and the Session run (x_prep/prims.mojo quantile_lerp / order_median, THE SCAN ORDER)
    ("mojolearn.quantile", "the plain-array form of the one quantile body (x_prep/prims.mojo quantile_lerp), timed "
     "inside the lanes whose fits call it: QuantileTransformer, RobustScaler, KBinsDiscretizer(strategy='quantile')"),
    ("mojolearn.percentile", "quantile at q / 100: the same body, timed with quantile's lanes"),
    ("mojolearn.nanquantile", "quantile of the non-NaN values: the same body, timed with quantile's lanes"),
    ("mojolearn.nanpercentile", "nanquantile at q / 100: the same body, timed with quantile's lanes"),
    ("mojolearn.median", "the plain-array form of the one median body (x_prep/prims.mojo order_median), timed inside "
     "the count-data recipes' lanes (highly_variable_genes' bin medians, normalize_total's median total)"),
    ("mojolearn.nanmedian", "median of the non-NaN values: the same body, timed with median's lanes"),
    ("mojolearn.cumsum", "the plain-array form of the Session's cumsum (THE SCAN ORDER of autograd/import_ops.mojo), "
     "timed inside the lanes whose programs run it (imported CumSum graphs, the Session's cumsum)"),
    ("mojolearn.cumprod", "the plain-array form of the Session's cumprod (its log-step product), timed with the "
     "Session's tensor-op lanes"),
    ("mojolearn.adapters.single_cell.*", "the single-cell front-ends' plan and name lookups (which step, which slots, "
                                         "name positions): call planning, no numeric work to race"),
    # lane verify-in-core round 3
    ("mojolearn.models.safetensors.widen_f16", "the safetensors loader's float16 -> float32 widening of one tensor, "
                                              "timed inside every safetensors model load lane; alone it is a copy "
                                              "with no library opponent (numpy astype is not a race)"),
    ("mojolearn.diagnostics.activity_*", "an activity marker pair; no compute"),
    ("mojolearn.*numeric_profile*", "getter or setter of the numeric profile; no compute"),
    ("mojolearn.set_numeric_mode", "a setter; no compute"),
    ("mojolearn.diagnostics.mode_policy_mask", "getter of the library's compiled mode policy; no compute"),
    ("mojolearn.cite", "the citation text of the installed library; no compute"),
    ("mojolearn.model_selection.scorer_call", "a scorer applied to an already fitted estimator: one predict and one "
     "metric, each measured on its own row"),
    ("mojolearn.gpu_arch*", "getter; no compute"),
    ("mojolearn.runtime_report", "getter; no compute"),
    ("mojolearn.*.from_checkpoint*", "a loader (disk-bound parse and weight load); the loaded model's compute is "
                                     "its family's lane"),
    ("mojolearn.*.from_pretrained", "a loader (disk-bound); the loaded model's compute is its family's lane"),
    ("mojolearn.*.load", "a loader (disk-bound); the loaded model's compute is its family's lane"),
    # (the `mojolearn.*.from_file` row left 2026-12-17 with the host-only classes that had it)
    # lane w701b (2026-12-22): PyTorch's layer classes a Sequential is built from (core/schema/nn_sequential.json, each
    # layer method's "declaration"), its loss classes and the two optimizers without a standalone step
    # (training/optim_member.mojo: "specifications"): each records its arguments and has no forward or step of its own
    *[("mojolearn." + _name, "a layer declaration for Sequential (PyTorch's class): it records the layer's arguments "
       "and has no forward of its own; the layer's compute is the Sequential's fit and predict (neural/sequential-*)")
      for _name in (
          "Linear", "LazyLinear", "ReLU", "Sigmoid", "Tanh", "Softmax", "LogSoftmax", "Dropout", "Flatten",
          "LazyConv1d", "LazyConv2d", "LazyConv3d", "ConvTranspose1d", "LazyConvTranspose1d", "LazyConvTranspose2d",
          "LazyConvTranspose3d", "AdaptiveAvgPool1d", "AdaptiveAvgPool3d", "AdaptiveMaxPool1d", "MaxPool3d",
          "AvgPool3d", "BatchNorm3d", "InstanceNorm1d", "InstanceNorm2d", "InstanceNorm3d", "GroupNorm", "RMSNorm",
          "SiLU", "GELU", "Softplus", "Identity", "LeakyReLU", "ELU", "PReLU", "Mish", "Hardswish", "Hardsigmoid",
          "ReLU6", "Hardtanh", "SELU", "CELU", "Softsign", "Tanhshrink", "LogSigmoid", "Hardshrink", "Softshrink",
          "Threshold", "Softmin", "GLU", "LSTM", "GRU", "RNN", "MultiheadAttention", "TransformerEncoderLayer",
          "TransformerDecoderLayer", "ZeroPad1d", "ZeroPad2d", "ConstantPad1d", "ConstantPad2d", "ReflectionPad1d",
          "ReflectionPad2d", "ReplicationPad1d", "ReplicationPad2d", "PixelShuffle", "PixelUnshuffle", "Sparsemax",
          "QuadraticProgram", "Equilibrium")],
    *[("mojolearn." + _name, "a loss specification for Sequential.configure (PyTorch's class): it records the loss's "
       "settings and computes nothing; the loss runs inside the Sequential's fit (neural/sequential-*)")
      for _name in (
          "MSELoss", "CrossEntropyLoss", "BCEWithLogitsLoss", "HuberLoss", "TokenCrossEntropyLoss", "L1Loss",
          "SmoothL1Loss", "NLLLoss", "KLDivLoss", "CTCLoss", "DiceLoss", "DiceCELoss", "BCELoss", "PoissonNLLLoss",
          "SoftMarginLoss", "MultiLabelSoftMarginLoss", "HingeEmbeddingLoss", "MultiMarginLoss")],
    *[("mojolearn." + _name, "an optimizer specification for Sequential.configure: it has no standalone step; its "
       "update runs inside the Sequential's fit")
      for _name in ("RAdam", "Adadelta")],
    ("mojolearn.*.parameter_registry", "a getter of the trainer's parameter names; no compute"),
    ("mojolearn.Distributed*", "multi-GPU, excluded from the single-GPU board (Andrew 2026-09-29, COVERAGE.md)"),
    ("mojolearn.PartitionedProgram", "multi-GPU program partition, excluded from the single-GPU board"),
    ("mojolearn.Coordinator", "multi-GPU worker coordination, excluded from the single-GPU board"),
    ("mojolearn.*KFold", "a splitter: returns fold row indices, no model compute (the model_selection lanes time "
                         "the search that uses it)"),
    ("mojolearn.*Leave*Out", "a splitter: returns fold row indices, no model compute"),
    ("mojolearn.*ShuffleSplit", "a splitter: returns fold row indices, no model compute"),
    ("mojolearn.TimeSeriesSplit", "a splitter: returns fold row indices, no model compute"),
    ("mojolearn.PredefinedSplit", "a splitter: returns fold row indices, no model compute"),
    ("mojolearn.ParameterGrid", "enumerates parameter combinations; no compute"),
    ("mojolearn.conformal.conformal_folds", "returns the fold of every row (a counter-based shuffle); no model "
                                            "compute (the cross-conformal lanes time the fits that use it)"),
    ("mojolearn.cross_vendor.ordered_fold", "the cross-vendor multi-device training's gradient fold over shard "
                                            "buffers: multi-GPU, excluded from the single-GPU board (COVERAGE.md)"),
    ("mojolearn.cross_vendor.state_hash", "a SHA-256 step witness the cross-vendor workers compare; a digest, not a "
                                          "race"),
    ("mojolearn.Worker", "one device's part of the cross-vendor multi-device training (connects to a Coordinator): "
                         "multi-GPU, excluded from the single-GPU board"),
    ("mojolearn.*State", "a model state container (decode / training state); its compute is the block's lane"),
    # lane w28-compose (2026-12-11): the composition containers run their members' fits and transforms in turn, each
    # member's work timed on its own lane; the container adds the hand-over of the members' outputs, no kernel of its own
    ("mojolearn.Pipeline", "a composition container: its members' fits and transforms in turn, each timed on its "
                           "own lane; no compute of its own"),
    ("mojolearn.FeatureUnion", "a composition container: its members' transforms, each timed on its own lane, "
                               "joined column-wise; no compute of its own"),
    ("mojolearn.ColumnTransformer", "a composition container: its members' transforms over column subsets, each "
                                    "timed on its own lane; no compute of its own"),
    ("mojolearn.TransformedTargetRegressor", "a composition container: the target transform and the regressor's "
                                             "fit, each timed on its own lane; no compute of its own"),
    # lane w550-a7 (2026-12-20): the new meta-estimators fit and ask clones of their base estimator, each the base's
    # own lane; what they add between the members' calls is a per-row vote, code or threshold on the host, no kernel
    ("mojolearn.OneVsOneClassifier", "a meta-estimator: one clone of its base per class pair, each the base's own "
                                     "lane; the vote adds no kernel"),
    ("mojolearn.OutputCodeClassifier", "a meta-estimator: one clone of its base per code column, each the base's "
                                       "own lane; the nearest code adds no kernel"),
    ("mojolearn.ClassifierChain", "a meta-estimator: one clone of its base per output along the chain, each the "
                                  "base's own lane; no compute of its own"),
    ("mojolearn.RegressorChain", "a meta-estimator: one clone of its base per output along the chain, each the "
                                 "base's own lane; no compute of its own"),
    ("mojolearn.SelfTrainingClassifier", "a meta-estimator: its base's fits and predict_proba over the rounds, each "
                                         "the base's own lane; no compute of its own"),
    ("mojolearn.FixedThresholdClassifier", "a meta-estimator: its base's fit and scores, the base's own lane; the "
                                           "threshold compare adds no kernel"),
    ("mojolearn.TunedThresholdClassifierCV", "a meta-estimator: its base's fold fits and scores, the base's own lane, "
                                             "and the scorer's metric per candidate threshold (its own lane)"),
    ("mojolearn.FrozenEstimator", "a container of an already fitted estimator: every call is that estimator's own "
                                  "lane; fit does nothing"),
    ("mojolearn.inspection.permutation_importance", "a fitted estimator's batched predicts and the scorer's metric "
                                                    "per shuffled block, each timed on its own lane"),
    ("mojolearn.inspection.partial_dependence", "a fitted estimator's batched predicts over the grid, its own lane; "
                                                "the average adds no kernel"),
    # lane w36-tools (2026-12-12): the composition containers' constructor functions (Pipeline / FeatureUnion /
    # ColumnTransformer with generated step names); the container they return is the n/a row above
    ("mojolearn.make_pipeline", "constructs a Pipeline (the composition container above); no compute"),
    ("mojolearn.make_union", "constructs a FeatureUnion (the composition container above); no compute"),
    ("mojolearn.make_column_transformer", "constructs a ColumnTransformer (the composition container above); no "
                                          "compute"),
    ("mojolearn.*DecodeSession", "the decode session of a block: timed by the neural *-decode-n rows (one decode "
                                 "call for all tokens); a per-token loop is never a board row"),
    ("mojolearn.GenerationStream", "a token stream over CausalLM.generate; per-token Python iteration is never a "
                                   "board row"),
    ("mojolearn.Checkpoint*", "a checkpoint file reader (disk-bound); no compute"),
    ("mojolearn.SafetensorsFile", "a weight file reader (disk-bound); no compute"),
    ("mojolearn.TensorInfo", "metadata record; no compute"),
    ("mojolearn.ModelPlan", "an import plan record; no compute"),
    ("mojolearn.HFConfig*", "a config record; no compute"),
    ("mojolearn.LearningRateTable", "a precomputed learning-rate table: call overhead, not a race (Andrew "
                                    "2026-11-17)"),
    ("mojolearn.*LR", "learning-rate schedule: call overhead, not a race (Andrew 2026-11-17)"),
    # (torch.optim.lr_scheduler's three whose names do not end in LR)
    *[("mojolearn." + _name, "learning-rate schedule: call overhead, not a race (Andrew 2026-11-17)")
      for _name in ("CosineAnnealingWarmRestarts", "ReduceLROnPlateau", "ChainedScheduler")],
    ("mojolearn.ParamGroup", "an optimizer parameter-group record; no compute"),
    ("mojolearn.BatchFeed", "a batch supplier record; its compute is the training lane's"),
    ("mojolearn.BatchSource*", "a batch supplier record; its compute is the training lane's"),
    ("mojolearn.UserObjective", "a user-objective record; its compute is the optimizer lane's"),
    # lane w813: scipy.optimize's value objects
    *[("mojolearn." + _name, "a record of parameters for minimize or root; its compute is theirs")
      for _name in ("NonlinearConstraint", "BroydenFirst", "BroydenSecond", "Anderson", "DiagBroyden", "LinearMixing",
                    "ExcitingMixing", "KrylovJacobian", "InverseJacobian")],
    ("mojolearn.UserModel", "a user-model record; its compute is the MCMC lane's"),
    ("mojolearn.UserStateSpace", "a user state-space record; its compute is the filter lane's"),
    ("mojolearn.GraphIR", "a graph description; its compute is ops.Program (neural/program-run)"),
    ("mojolearn.lowbit.BF16Weight", "a weight wrapper record (checks and fields); no compute"),
    ("mojolearn.lowbit.Int8Weight", "a weight wrapper record (checks and fields); no compute"),
    ("mojolearn.lowbit.format_of", "a getter of a weight dict's stored format; no array compute"),
    ("mojolearn.lowbit.is_packed", "a dtype check of one value; no compute"),
    # (the "mojolearn.*.has_*" row left with linalg.has_bf16, lane w641: it is linalg.profile().has_bf16 now)
    ("mojolearn.ops.BatchSource.seal", "writes the content digests of a shard directory's index once (disk-bound "
                                       "setup of a training position); no model compute"),
    ("mojolearn.ops.gradcheck", "checks a custom op's backward against finite differences: a testing tool, never "
                                "product work to time"),
    # lane old-python-tools (2026-12-08): the C library's remaining names with no compute of their own
    ("mojolearn.check", "the GPU-versus-CPU bit comparison of the verification tooling; not a race"),
    ("mojolearn.recipe", "describes how a model is made for verify (a record); no compute"),
    ("mojolearn.vendor", "getter; no compute"),
    ("mojolearn.numeric_mode", "getter; no compute"),
    ("mojolearn.linalg.profile", "getter of the matrix-product profile record; no compute"),
    ("mojolearn.linalg.require_identical", "a build check that refuses a fast build; no compute"),
    # (lane w641, 2026-12-23: the row "mojolearn.linalg_fast.*" is gone with the module, decision D5: its kernels serve
    # linalg.to_bf16 / from_bf16 / matmul_bf16 in the fast Apple library, which keep their own rows)
    ("mojolearn.*Tokenizer.from_*", "a constructor from vocabulary files or token bytes (disk-bound load); the "
                                    "tokenizer's compute is algos/bpe-encode"),
    ("mojolearn.NonlinearMixedEffects.from_nmtran", "a constructor from an NM-TRAN control stream (text parse); the "
                                                    "estimator's fit is its family's lane"),
    ("mojolearn.pharmacometrics.read_nmtran", "parses an NM-TRAN control stream to a model specification (text, "
                                              "no array compute)"),
    ("mojolearn.importers.onnx.read", "one-time model import (an ONNX file parse, disk-bound); the imported "
                                      "program's compute is ops.Program, timed by neural/program-run"),
    ("mojolearn.exporters.onnx.write", "one-time model export (an ONNX file write, disk-bound); no array compute "
                                       "beyond copying the fitted arrays out"),
    ("mojolearn.*LanguageModelConfig", "a config record (the decoder's dimensions); no compute"),
    ("mojolearn.TokenizedCorpus", "a prepared-corpus record (cached token ids and vocabulary); no compute"),
    ("mojolearn.TokenBatches", "a batch supplier record over a tokenized corpus; its compute is the training lane's"),
    ("mojolearn.TrainedBpeVocabulary", "a vocabulary record returned by BpeVocabularyTrainer.train (timed by "
                                       "algos/bpe-train); no compute"),
    ("mojolearn.lm_corpus.prepare", "one-time corpus preparation (read, tokenize once, cache on disk): disk-bound "
                                    "setup, never a board row"),
    ("mojolearn.lm_corpus.require_vocabulary", "a vocabulary check; no compute"),
    ("mojolearn.lm_corpus.tokenizer_for", "a checked tokenizer factory; no compute"),
    ("mojolearn.models.tokenizer.pattern_name", "a name lookup of a pre-tokenization pattern; no compute"),
    ("mojolearn.Autoregressive", "a GEE working-correlation specification; its compute is GEE.fit "
                                 "(algos/mixedmodels-gee)"),
    ("mojolearn.Independence", "a GEE working-correlation specification; its compute is GEE.fit "
                               "(algos/mixedmodels-gee)"),
    ("mojolearn.Gaussian", "a GLM family specification; its compute is GEE / MixedGLM fit "
                           "(algos/mixedmodels-gee, algos/mixedmodels-mixedglm)"),
    ("mojolearn.Poisson", "a GLM family specification; its compute is GEE / MixedGLM fit "
                          "(algos/mixedmodels-gee, algos/mixedmodels-mixedglm)"),
    ("mojolearn.BearingsOnly", "a state-space model specification; its compute is ParticleFilter.filter "
                               "(algos/seqmc-particle-filter)"),
    ("mojolearn.*LinearGauss", "a state-space model specification (LinearGauss, MVLinearGauss); its compute is "
                               "ParticleFilter.filter (algos/seqmc-particle-filter)"),
    ("mojolearn.HierarchicalNormalModel", "a Bayesian model specification; its compute is MCMC.run "
                                          "(algos/bayes-mcmc-nuts)"),
    ("mojolearn.LinearRegressionModel", "a Bayesian model specification; its compute is MCMC.run "
                                         "(algos/bayes-mcmc-nuts)"),
    ("mojolearn.LogisticRegressionModel", "a Bayesian model specification; its compute is MCMC.run "
                                          "(algos/bayes-mcmc-nuts)"),
    ("mojolearn.CompoundKernel", "a GP kernel specification that names a multi-class classifier's fitted kernels; "
                                 "no compute"),
    ("mojolearn.Matern", "a GP kernel specification; its compute is the GP fit (classical2/gpr, classical2/gpc)"),
    ("mojolearn.RationalQuadratic", "a GP kernel specification; its compute is the GP fit (classical2/gpr, "
                                    "classical2/gpc)"),
    ("mojolearn.ExpSineSquared", "a GP kernel specification; its compute is the GP fit (classical2/gpr, "
                                 "classical2/gpc)"),
    ("mojolearn.DotProduct", "a GP kernel specification; its compute is the GP fit (classical2/gpr, classical2/gpc)"),
    ("mojolearn.PairwiseKernel", "a GP kernel specification; its compute is the GP fit (classical2/gpr, "
                                 "classical2/gpc)"),
    ("mojolearn.Exponentiation", "a GP kernel specification; its compute is the GP fit (classical2/gpr, "
                                 "classical2/gpc)"),
    ("mojolearn.Generator", "a seed and stream specification for initialization and dropout; its draws run inside "
                            "the neural fit lanes"),
    ("mojolearn.GradScaler", "a loss-scaling specification for float16 autocast; the fast-mode AMP lane "
                             "(seq-amp-fit) runs bfloat16, which needs no loss scaling"),
    ("mojolearn.ParameterSampler", "enumerates sampled parameter combinations; no compute"),
    ("mojolearn.MonteCarloMethod", "a configuration record of a hypothesis test; no compute"),
    ("mojolearn.PermutationMethod", "a configuration record of a hypothesis test; no compute"),
    ("mojolearn.BootstrapMethod", "a configuration record of a confidence interval; no compute"),
    ("mojolearn.stats.ttest_confidence_interval", "a scalar formula over one t-test result's fields; no array compute"),
    ("mojolearn.*.write_*", "a file writer (disk-bound): the readers are timed (algos/reader-*)"),
    ("mojolearn.*.catalog", "a catalog listing; no compute"),
    ("mojolearn.*.supported_ops", "a listing; no compute"),
    ("mojolearn.*.verify_catalog_entry", "the verify tooling; no compute"),
    # (multi-GPU names match NOT_MEASURED's mojolearn.Parallel*; the several-GPU Sequential fit is a keyword,
    # Sequential.fit(devices=...), of a name the single-GPU lanes cover: excluded by the same standing rule)
)


def not_measured(name, api=False):
    for pattern, why in NOT_MEASURED + (API_NOT_MEASURED if api else ()):
        if fnmatch.fnmatchcase(name, pattern):
            return why
    return None


def _bb():
    import bench_board as B
    return B


def lane_tokens(family, lane):
    """The public-name tokens (as the drivers spell them, without `mojolearn.`) a lane calls."""
    B = _bb()
    key = "%s/%s" % (family, lane)
    if family == "algos":
        spec = B.ALGOS.LANES[lane]
        # a SelectKBest lane calls its score function inside the timed fit (bench_board_algos select-* lanes)
        return tuple(spec["ours"]) + ((spec["score_func"],) if spec.get("score_func") else ())
    if family == "neural":
        text = (B.NEURAL.LANE_TEXT.get(lane) or ("",))[0]
        found = re.findall(r"mojolearn\.([A-Za-z_][\w.]*?)\(", text)
        found = [re.sub(r"\.(load|from_pretrained|decode_session)$", "", t) for t in found]
        return tuple(dict.fromkeys(found + list(NEURAL_EXTRA.get(key, ()))))
    return DRIVER_CLASSES.get(key, ())


class Names:
    """Public alias -> inventory canonical name (aliases from public_runtime_inventory.public_names)."""

    def __init__(self, canonicals, groups):
        self.canonicals = set(canonicals)
        self.full, self.tail = {}, collections.defaultdict(set)
        for aliases in groups:
            members = set(aliases)
            target = next((c for c in sorted(members) if c in self.canonicals), None)
            if target is None:
                continue
            for a in members:
                # (round r32: sparse.linalg.expm took the bare alias `expm` from linalg.expm, the last group
                # winning) an alias two names claim goes to the one of the shorter module path, then the smaller
                # spelling: the same answer in any order of the groups
                held = self.full.get(a)
                if held is None or (target.count("."), target) < (held.count("."), held):
                    self.full[a] = target
                self.tail[a.rsplit(".", 1)[-1]].add(target)
        for c in self.canonicals:
            self.full.setdefault(c, c)
            self.tail[c.rsplit(".", 1)[-1]].add(c)

    def resolve(self, token):
        """The canonical name of a lane token, or None (an unknown or ambiguous short name)."""
        hit = self.full.get("mojolearn." + token) or self.full.get(token)
        if hit:
            return hit
        cands = self.tail.get(token.rsplit(".", 1)[-1]) or set()
        return next(iter(cands)) if len(cands) == 1 else None


def inventory(root=REPO):
    """({canonical: {"family", "methods"}}, Names): the C library's public names (api_inventory). Lane
    old-python-tools (2026-12-08): the old runtime inventory (tools/public_runtime_inventory.py, a source walk of the
    old Python package) is gone; the product's names are the C library's."""
    return api_inventory(root)


API_JSON = "src/capi/mojolearn_api.json"  # repository-relative (the sources are under src/ since 2026-12-09)


def api_inventory(root=REPO):
    """({canonical: {"family", "methods"}}, Names) over the C library's public names (lane measure-lists,
    2026-12-08): every estimator of capi/mojolearn_api.json as mojolearn.<name>, every function as
    mojolearn.<path> (its module path: signal.lfilter, adapters.h5ad.read_h5ad), each function's bare name an alias
    when no other public name ends with it. Reads only the committed JSON (standard library).

    One function served under two paths (the same name, doc and signature; there were such twins until lane w520-d1
    deleted them, plan NO_DUPLICATES T1, T4) is ONE public name: the first path in the JSON is its row
    and the other path an alias of it, so a lane that calls either spelling covers it (lane old-python-tools
    2026-12-08). Same-named functions whose doc or signature differ (resample.bootstrap and
    parallel_classical.bootstrap) stay separate rows."""
    with open(Path(root, API_JSON)) as fh:
        doc = json.load(fh)
    rows, groups, served = {}, [], {}
    for e in doc.get("estimators") or []:
        rows["mojolearn." + e["name"]] = {"family": e.get("family") or "", "methods": []}
    for f in doc.get("functions") or []:
        path = f.get("path") or f["name"]
        canon = "mojolearn." + path
        same = (f["name"], f.get("doc") or "", json.dumps(f.get("signature"), sort_keys=True))
        first = served.setdefault(same, canon)
        if first != canon:
            groups.append([first, canon])
            continue
        module = f.get("module") or (path.rsplit(".", 1)[0] if "." in path else "")
        rows[canon] = {"family": module, "methods": []}
        if path != f["name"]:
            groups.append([canon, "mojolearn." + f["name"]])
    return rows, Names(rows, groups)


def plans():
    """{vendor: {race id: race}} of the board plan and {vendor: set(race ids)} of the gate smoke plan."""
    B = _bb()
    import gpu_gap_campaign as G
    plan = {v: {r["id"]: r for r in B.plan_races(v, ["identical"])} for v in VENDORS}
    smoke = {v: {r["id"] for r in G.selected_plan(v, None, smoke=True, cpu_fallback=True)} for v in VENDORS}
    return plan, smoke


def stored_pairs(boards=None, root=REPO):
    """{vendor: {"family/lane": Counter(MATCHED|unchecked|refused)}} over the stored main boards."""
    B = _bb()
    out = {}
    for vendor, rel in (boards or MAIN_BOARDS).items():
        path = Path(root, rel)
        counts = collections.defaultdict(collections.Counter)
        if path.is_file():
            doc = json.loads(path.read_text())
            rep = B.pair_report(doc)
            for state in ("unchecked", "refused"):
                for row in rep[state]:
                    counts[lane_key(row["race"])][state] += 1
            for rid, rr in (doc.get("races") or {}).items():
                for c in rr.get("cells") or []:
                    if (B.PAIR.is_opponent(c) and c.get("median_ms") and c.get("status") in B.TIMED_STATUSES
                            and B.PAIR.params_state(rr, c)[0] == B.PAIR.PAIR_MATCHED):
                        counts[lane_key(rid)]["MATCHED"] += 1
                counts[lane_key(rid)]["raced"] += 1
        out[vendor] = counts
    return out


def refused_by_name(keys):
    """'arm: reason; ...' of the opponents the algos lanes `keys` refuse by name (bench_board_algos LANES
    `refused`, printed by not_planned), or ''."""
    B = _bb()
    out = []
    for k in keys:
        fam, lane = k.split("/", 1)
        if fam == "algos":
            out += ["%s: %s" % (a, str(why)[:160]) for a, why in sorted(B.ALGOS.LANES[lane].get("refused", {}).items())]
    return "; ".join(out)


def lane_key(race_id):
    return "/".join(str(race_id).split("/")[:2])


def lane_map(plan):
    """{"family/lane": {"vendors": {vendor: [race ids]}, "tokens", "opponents": {vendor: [...]}, "infer"}}."""
    B = _bb()
    lanes = {}
    for vendor, races in plan.items():
        for rid, r in races.items():
            key = "%s/%s" % (r["family"], r["lane"])
            e = lanes.setdefault(key, {"vendors": {}, "opponents": {}, "tokens": lane_tokens(r["family"], r["lane"]),
                                       "infer": _has_infer(B, r)})
            e["vendors"].setdefault(vendor, []).append(rid)
            e["opponents"][vendor] = sorted(set(e["opponents"].get(vendor, [])) | set(r.get("opponents") or []))
    return lanes


def _has_infer(B, race):
    if race["family"] == "algos":
        return bool(B.ALGOS.has_infer(race["lane"]))
    try:
        return bool(B.INFER.plan_cells(dict(race)))
    except Exception:  # noqa: BLE001 - a planner without inference cells for this family
        return False


def coverage(root=REPO, boards=None, api=True):
    """Over the C library's names (api_inventory), with API_NOT_MEASURED beside NOT_MEASURED (lane measure-lists,
    2026-12-08; the only inventory since lane old-python-tools: `api` stays for callers and is always taken)."""
    api = True
    rows, names = api_inventory(root)
    plan, smoke = plans()
    lanes = lane_map(plan)
    pairs = stored_pairs(boards, root)
    by_name = collections.defaultdict(list)
    unresolved = {}
    for key, e in sorted(lanes.items()):
        for token in e["tokens"]:
            canonical = names.resolve(token)
            if canonical is None:
                unresolved.setdefault(key, []).append(token)
                continue
            by_name[canonical].append(key)
    out = []
    for name in sorted(rows):
        r = rows[name]
        keys = sorted(set(by_name.get(name, [])))
        if not keys and name in INDIRECT and INDIRECT[name][0] in lanes:
            lane, why = INDIRECT[name]
            out.append(dict(name=name, family=r["family"], recipe="%s[indirect]" % lane,
                            smoke="yes" if all(rid in smoke[v] for v, rids in lanes[lane]["vendors"].items()
                                               for rid in rids) else "NO",
                            opponent="-", params_state="see " + lane, action="covered (indirect: %s)" % why))
            continue
        if not keys:
            why = not_measured(name, api)
            out.append(dict(name=name, family=r["family"], recipe="-", smoke="-", opponent="-",
                            params_state="-", action=("n/a: " + why) if why else "add-recipe"))
            continue
        recipe = ",".join("%s[%s]" % (k, "fit+infer" if lanes[k]["infer"] else "fit") for k in keys)
        in_smoke = all(rid in smoke[v] for k in keys for v, rids in lanes[k]["vendors"].items() for rid in rids)
        opp = ";".join("%s:%s" % (v[:2] if v == "nvidia" else v, "|".join(
            sorted({a for k in keys for a in lanes[k]["opponents"].get(v, [])})) or "none") for v in VENDORS)
        counts = collections.Counter()
        raced = 0
        for v in VENDORS:
            for k in keys:
                c = pairs.get(v, {}).get(k) or {}
                raced += c.get("raced", 0)
                for s in ("MATCHED", "unchecked", "refused"):
                    counts[s] += c.get(s, 0)
        has_opp = any(lanes[k]["opponents"].get(v) for k in keys for v in VENDORS)
        if not has_opp:
            refused = refused_by_name(keys)
            if refused:
                state = "refused-by-name"
                action = "covered (ours alone; opponent refused by name, listed in not_planned: %s)" % refused
            else:
                state, action = "no-opponent", "covered (ours alone: no peer library implements it on these vendors)"
        elif not raced:
            state, action = "not raced", "race"
        else:
            state = "MATCHED=%d unchecked=%d refused=%d" % (counts["MATCHED"], counts["unchecked"], counts["refused"])
            action = "covered" if counts["MATCHED"] and not (counts["unchecked"] or counts["refused"]) else "re-race"
        if not in_smoke:
            action += "; smoke-missing"
        out.append(dict(name=name, family=r["family"], recipe=recipe, smoke="yes" if in_smoke else "NO",
                        opponent=opp, params_state=state, action=action))
    return out, unresolved


COLUMNS = ("name", "family", "recipe", "smoke", "opponent", "params_state", "action")


def to_tsv(rows):
    lines = ["\t".join(COLUMNS)]
    lines += ["\t".join(str(r[c]) for c in COLUMNS) for r in rows]
    return "\n".join(lines) + "\n"


def body_names(root=REPO):
    """The rows that are no public name: the functions only a class's method calls (tools/ops/method_bodies.py). They keep
    their rows (a lane that times the class times them) and are counted apart."""
    if str(Path(HERE, "ops")) not in sys.path:
        sys.path.append(str(Path(HERE, "ops")))
    from method_bodies import method_bodies
    with open(Path(root, API_JSON)) as fh:
        return {"mojolearn." + path for path in method_bodies(json.load(fh).get("functions") or [])}


def summary(rows, bodies=()):
    c = collections.Counter(r["action"].split(":")[0].split(";")[0].split(" (")[0] for r in rows)
    hidden = sum(r["name"] in bodies for r in rows)
    return dict(names=len(rows) - hidden, method_bodies=hidden, actions=dict(sorted(c.items())),
                smoke_missing=sum(r["smoke"] == "NO" for r in rows))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path)
    p.add_argument("--summary", action="store_true")
    p.add_argument("--api", action="store_true",
                   help="kept for old command lines: the C library's public names are the only inventory")
    args = p.parse_args(argv)
    rows, unresolved = coverage(REPO)
    if args.out:
        args.out.write_text(to_tsv(rows))
    s = summary(rows, body_names())
    s["unresolved_lane_tokens"] = unresolved
    print(json.dumps(s, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
