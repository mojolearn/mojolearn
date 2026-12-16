# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KernelPCA's member words (XNEIGHBORS member kind 3, core/xneighbors_member.mojo), in a leaf both sides import:
the member and the public KernelPCA adapter (bindings/kpca_native_door.mojo, linked into the decomposition host
image), so that image does not compile in the whole x_neighbors member (lane L4d, wave 6). The member's own names
(`XNEIGHBORS_KIND_KERNEL_PCA`, `KP_BLOCK_*`) are these values.

THE PUBLIC TRANSFORM WORDS (`call.block` of MEMBER_OP_TRANSFORM, family-local, values no KernelPCA block takes; any
other block word, 0 for every earlier caller: the transform as before):
  * KPCA_QUERY_CURRENT: the old public door's transform (bindings/kpca_native_door.mojo `kpca_transform`,
    recoverable at 742af83e5c). The scaled alphas are computed from the state's CURRENT eigenvectors / eigenvalues
    words at every call (the public eigenvectors_ / eigenvalues_ are views of those words: an in-place write
    reaches the next transform, as the door's per-call `_kpca_scaled_alphas` read it; a cache kept per state
    would miss it, 6a5eba1ce5), and the kernel options are the caller's current ones, `call.params` = 4 Float64
    words [kernel code, degree, gamma, coef0] (the door read kernel, degree and coef0 from the parameters and
    gamma from `_gamma` at every transform). The caller made the door's query checks (precomputed width,
    buffer cover, feature width) before it read the kernel code, in the door's order: the member does not repeat
    them.
  * KPCA_FIT_ALPHAS: fit_transform's result, the fitted rows' unscaled alphas (the door's `kpca_fit_transform`
    alpha step, `scale=False`), into `dst` (fitted rows x kept); X is not read. With no kept component `dst`
    holds no word and is not read (the door's empty result).

SERIAL BY NATURE: constants only.
"""
from core.member_abi import MEMBER_BLOCK_FAMILY

comptime KPCA_MEMBER_KIND = 3
comptime KPCA_BLOCK_ROWS = MEMBER_BLOCK_FAMILY
comptime KPCA_BLOCK_VALUES = MEMBER_BLOCK_FAMILY + 1
comptime KPCA_BLOCK_VECTORS = MEMBER_BLOCK_FAMILY + 2
comptime KPCA_BLOCK_COLUMNS = MEMBER_BLOCK_FAMILY + 3
comptime KPCA_BLOCK_TOTAL = MEMBER_BLOCK_FAMILY + 4
comptime KPCA_BLOCK_GAMMA = MEMBER_BLOCK_FAMILY + 5
#: fit_inverse_transform=True only (lane w7-core): the pre-image map's dual_coef_ (fitted rows x features) and
#: X_transformed_fit_ (fitted rows x kept), scikit-learn's `_fit_inverse_transform` attributes.
comptime KPCA_BLOCK_DUAL = MEMBER_BLOCK_FAMILY + 6
comptime KPCA_BLOCK_TRANSFORMED = MEMBER_BLOCK_FAMILY + 7
comptime KPCA_QUERY_CURRENT = MEMBER_BLOCK_FAMILY + 40
comptime KPCA_FIT_ALPHAS = MEMBER_BLOCK_FAMILY + 41
#: The count of `call.params` words of a KPCA_QUERY_CURRENT transform.
comptime KPCA_QUERY_WORDS = 4
