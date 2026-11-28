# SPDX-License-Identifier: Apache-2.0
"""The tree expansion's rows of the class-name tables (the ensembles and
meta-estimators of `_trees_*`): the digest fields (`_digest_fields`, which
holds the mechanism and says what each table means) and the validation sets
(`_sk_validate`). Entered once, at the import of `_trees_common`, before any
tree algorithm module defines a class; moved verbatim from those two files
(lane py-algo-a3, 2026-11-28). `_GBDTAdapter`'s row is in
`_digest_rows_trees.py`."""
from . import _digest_fields, _sk_validate

EXTRA_BY_NAME = {
    # tree ensembles and meta-estimators (bindings/trees_public_boost_door.mojo, trees_public_meta_door.mojo).
    # A member estimator contributes its own digest.
    "_DARTBase": ("_bag_at", "_KIND"),
    "RandomTreesEmbedding": ("_tree_base", "_node_col"),
    "_StackingBase": ("_widths_", "_binary"),
    "MultiOutputRegressor": ("_multi_ridge",),
    # bagging: the members as one forest (`_batched` = (forest, the unfitted base)) or as a member list
    # (`_estimators`), and each member's out-of-bag rows (bindings/trees_public_boost_door.mojo)
    "_BaggingBase": ("_batched", "_estimators", "_oob_rows"),
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME)
# the X finiteness scan here before fit, predict and transform (`_sk_validate`)
_sk_validate.rows(scans_x_here="CalibratedClassifierCV OneVsRestClassifier RandomTreesEmbedding".split())
