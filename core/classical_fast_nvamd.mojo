# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`fast` on NVIDIA and AMD for the classical families: opt-in arms (lane fast-classical, 2026-12-02).

The `fast` set of NVIDIA and AMD (`bindings/merged_build.sh`, no `-D MOJOLEARN_NUMERIC_IDENTICAL`, so
`GLOBAL_NUMERIC_MODE == NUMERIC_FAST`) compiles many classical FAST routes behind
`GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU`. Off Apple those gates are False, so the
NVIDIA and AMD `fast` binaries run the older route of the identical algorithm (and, where the identical
column has since been given a faster `GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL` route, a route slower
than `identical` itself: eigh is the Jacobi in `fast` on an L40S, the tridiagonal route in `identical`).

Each constant below opens ONE such route on the NVIDIA and AMD columns of the `fast` set, behind its own
define, default off, until the NVIDIA L40S A/B decides (AGENTS.md "Experiments"; part 8: NVIDIA only;
AMD takes the same source untimed). Every route opened here was read for Apple-only constructs before
it was listed: none uses an AIR intrinsic, a simdgroup matrix, unified-memory zero copy or a 32-lane
warp assumption without a block barrier (the zero-copy MiniBatchKMeans input and every other
Apple-only sibling keep their own `TARGET_HAS_APPLE_GPU` term). The kernels are the Apple-measured
FAST kernels unchanged; only their gate gains the NVIDIA/AMD arm.

`identical` is untouched: every constant here is False when `GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL`
(the identical set, the CPU column and a `-D MOJOLEARN_MODE_FAST_ROWS` build alike), whatever defines
are passed, so the identical binaries compile the same constants as before. A define passed to an
identical build is inert, not an error: the release build hands one define list to both sets.

    define (-D)                                 opens (gate, file)                                   estimators
    MOJOLEARN_CLASSICAL_FAST_EIGH_TRIDIAG       EIGH_FAST_TRIDIAG, x_decomp/eigh_tridiag.mojo        eigh, PCA(covariance_eigh), KernelPCA dense, ...
    MOJOLEARN_CLASSICAL_FAST_QN_BLOCKS          QN_FAST_BLOCKS, glm/impl/qn/glm_base.mojo            LogisticRegression (binary), LinearSVC, LinearSVR
    MOJOLEARN_CLASSICAL_FAST_QN_LSVR            QN_FAST_APPLE (slim, line-search batch, fused,       LogisticRegression (binary), LinearSVC, LinearSVR
                                                tiled, device convergence), glm_base.mojo
    MOJOLEARN_CLASSICAL_FAST_QN_XTDZ            QN_FAST_XTDZ / QN_FAST_COALESCED, glm_base.mojo      LogisticRegression (multinomial), every QN gradient
    MOJOLEARN_CLASSICAL_FAST_RIDGE_GRAM         XL_RIDGE_FAST_GRAM, x_linear/fast_gram.mojo          Ridge, RidgeClassifier, RidgeCV (k-fold)
    MOJOLEARN_CLASSICAL_FAST_HUBER_LBFGS        HUBER_DEVICE_LBFGS, x_linear/huber_fast.mojo         HuberRegressor
    MOJOLEARN_CLASSICAL_FAST_RBF_RESIDENT       KM_FAST_RBF_RESIDENT, kernel_methods/rbf_resident     RBFSampler.fit_transform
    MOJOLEARN_CLASSICAL_FAST_MINIBATCH_DEV      MINIBATCH_FAST_DEV, x_cluster/minibatch_fast.mojo    MiniBatchKMeans
    MOJOLEARN_CLASSICAL_FAST_UMAP_FUSED_EPOCH   UMAP_FUSED_EPOCH, umap/optimizer_fast.mojo           UMAP (2 or 3 components)

Quality the A/B shows beside time (FP32 accumulation everywhere, the same estimator and stopping rule):
docs/plans/FAST_PASS_AB_QUEUE_2026-12-02.tsv names the metric per define.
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

comptime CF_EIGH_TRIDIAG = CLASSICAL_FAST_NVAMD and is_defined["MOJOLEARN_CLASSICAL_FAST_EIGH_TRIDIAG"]()
comptime CF_QN_BLOCKS = CLASSICAL_FAST_NVAMD and is_defined["MOJOLEARN_CLASSICAL_FAST_QN_BLOCKS"]()
comptime CF_QN_LSVR = CLASSICAL_FAST_NVAMD and is_defined["MOJOLEARN_CLASSICAL_FAST_QN_LSVR"]()
comptime CF_QN_XTDZ = CLASSICAL_FAST_NVAMD and is_defined["MOJOLEARN_CLASSICAL_FAST_QN_XTDZ"]()
comptime CF_RIDGE_GRAM = CLASSICAL_FAST_NVAMD and is_defined["MOJOLEARN_CLASSICAL_FAST_RIDGE_GRAM"]()
comptime CF_HUBER_LBFGS = CLASSICAL_FAST_NVAMD and is_defined["MOJOLEARN_CLASSICAL_FAST_HUBER_LBFGS"]()
comptime CF_RBF_RESIDENT = CLASSICAL_FAST_NVAMD and is_defined["MOJOLEARN_CLASSICAL_FAST_RBF_RESIDENT"]()
comptime CF_MINIBATCH_DEV = CLASSICAL_FAST_NVAMD and is_defined["MOJOLEARN_CLASSICAL_FAST_MINIBATCH_DEV"]()
comptime CF_UMAP_FUSED_EPOCH = CLASSICAL_FAST_NVAMD and is_defined["MOJOLEARN_CLASSICAL_FAST_UMAP_FUSED_EPOCH"]()
