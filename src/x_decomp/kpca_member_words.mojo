# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KernelPCA's member words (XNEIGHBORS member kind 3, cluster/xneighbors_member.mojo), in a leaf. The member's own
names (`XNEIGHBORS_KIND_KERNEL_PCA`, `KP_BLOCK_*`) are these values.

SERIAL BY NATURE: constants only.
"""
from core.abi.abi_core import MEMBER_BLOCK_FAMILY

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
