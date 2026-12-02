# SPDX-License-Identifier: Apache-2.0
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
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from core.accelerator_target import TARGET_HAS_AMD_GPU, TARGET_HAS_APPLE_GPU, TARGET_HAS_NVIDIA_GPU

#: The NVIDIA and AMD columns of the `fast` set: never Apple (its routes are already on), never the host
#: column, never an identical build.
comptime CLASSICAL_FAST_NVAMD = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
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
