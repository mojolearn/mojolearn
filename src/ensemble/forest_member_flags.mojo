# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A forest member flag another family sets on a forest FIT (lane untangle2-meta, 2026-12-09: SPLIT out of
ensemble/forest_member_run.mojo with its statements unchanged; that module imports it back). The Parallel family's
tree-ID shards (parallel/parallel_fn_entry.mojo) set it on the forest member's call, so they name this word, not the
forest member's run. Words only: no import, no state."""

#: THE TREE START (lane typed-core-L3, wave 4h): a FIT whose `call.flags` has `FM_FLAG_TREE_START` is a tree-ID
#: shard (`_fit_with_tree_start`): `call.value` holds the first global tree ID, an integer, passed to the image
#: as the shard door's ForestFit `tree_start` (the trees' seeds and ids start there). Family-local flag; off (every
#: older caller), a fit starts at tree 0 as before.
comptime FM_FLAG_TREE_START = 281474976710656   # 2^48
# lane untangle3 (2026-12-09): the slot-count word of a forest member's parameter words, moved unchanged out of
# ensemble/forest_member_run.mojo so the META member's AdaBoost and Bagging config decode names it without the run
comptime FM_WORD_SLOTS = 12
#: `call.flags` of MEMBER_OP_FIT (lane w4-core-owed): this fit also keeps EACH TREE's own normalized feature
#: importances (the importance bodies' `per_tree`, XF_SHAPE_TREE_IMPORTANCE), exported by name as
#: FM_BLOCK_TREE_IMPORTANCES (MEMBER_BLOCK_FAMILY 64 + 25: trees x features float32). Set by a Bagging's batched
#: forest only (ensemble/ensemble_member.mojo `_fit_bag_batched`): its member trees' feature_importances_
#: (ensemble/meta_admit_result.mojo `_batched_trees`)
comptime FM_FLAG_TREE_IMPORTANCE = 4503599627370496   # 2^52
comptime FM_BLOCK_TREE_IMPORTANCES = 89
#: THE NODE COUNTS (2026-12-15): each node's training row count (the split search's `InstanceCount`, bootstrap
#: draws counted with their multiplicity: scikit-learn's `tree_.weighted_n_node_samples` of a fit without sample
#: weights), int32 1 x nodes, kept by every fit from the image's export (XF_EXPORT_INTO's optional sixth array) and
#: saved in the model file (`n_node_samples`). A fit over a weighted objective (sample_weight or class_weight reaching
#: the split and leaf sums: every such fit but a forest's weight-drawn bootstrap, which fits its drawn rows by count)
#: keeps each node's summed row weights in the fit's fixed-point weight units instead (`weighted_n_node_samples`
#: times the fit's weight scale, a power of two; the leaf pass's own integer totals, folded up each tree at the
#: export: ensemble/forest_export_binding_impl.mojo `forest_export_tree_covers`). Either way the array is the cover
#: each node saw, and only ratios within a tree are meaningful across fits.
#: MEMBER_BLOCK_FAMILY 64 + 28: above RandomTreesEmbedding's forest_ blocks (FM_BLOCK_RTE_FOREST + 0 .. 6 = 85 .. 91,
#: which its export tests first), so an embedding's walk exports its counts under their own number. In the index walk
#: when held; a state imported from a file written before they were kept holds none (AttributeError). Read by
#: TreeExplainer made without background data (shap's path-dependent covers: xtrees/explain_member.mojo), by a
#: Bagging's tree slices and by an AdaBoost round's import.
comptime FM_BLOCK_NODE_COUNTS = 92
