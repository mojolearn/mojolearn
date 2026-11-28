# SPDX-License-Identifier: Apache-2.0
"""The cluster expansion's rows of the digest field tables (`_digest_fields`,
which holds the mechanism and says what each table means). Entered once, at
the import of `_cluster_common`, before any cluster algorithm module defines
a class; moved verbatim from `_digest_fields.py` (lane py-algo-a3,
2026-11-28). The cluster family has no row in the validation sets."""
from . import _digest_fields

EXTRA_BY_NAME = {
    # clustering (bindings/cluster_fit_public_native_pack.mojo, providers/python/member_xcluster_boundary_door.mojo)
    "BisectingKMeans": ("_tree_centers",),
    "BayesianGaussianMixture": ("_full_pchol", "_log_consts", "_score_words"),
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME)
