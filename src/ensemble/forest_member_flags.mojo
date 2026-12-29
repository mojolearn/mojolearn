# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A forest member flag another family sets on a forest FIT (lane untangle2-meta, 2026-12-09: SPLIT out of
ensemble/forest_member_run.mojo with its statements unchanged; that module imports it back). The Parallel family's
tree-ID shards (parallel/parallel_fn_entry.mojo) set it on the forest member's call, so they name this word, not the
forest member's run. Words only: no import, no state (one function, `fm_saved_words`, moved here by lane w520-s4a)."""

#: THE TREE START (lane typed-core-L3, wave 4h): a FIT whose `call.flags` has `FM_FLAG_TREE_START` is a tree-ID
#: shard (`_fit_with_tree_start`): `call.value` holds the first global tree ID, an integer, passed to the image
#: as the shard door's ForestFit `tree_start` (the trees' seeds and ids start there). Family-local flag; off (every
#: older caller), a fit starts at tree 0 as before.
comptime FM_FLAG_TREE_START = 281474976710656   # 2^48
# lane untangle3 (2026-12-09): the slot-count word of a forest member's parameter words, moved unchanged out of
# ensemble/forest_member_run.mojo so the META member's AdaBoost and Bagging config decode names it without the run
comptime FM_WORD_SLOTS = 12
#: The RF layout's `warm_start` parameter slot (ensemble/forest_member_run.mojo THE WARM START says why it is slot 6):
#: read by the forest member, written by core/schema/forest.json and by a warm Bagging's one forest
#: (ensemble/ensemble_member.mojo `_forest_grown`).
comptime FM_RF_SLOT_WARM = 6
#: `call.flags` of MEMBER_OP_FIT (lane w4-core-owed): this fit also keeps EACH TREE's own normalized feature
#: importances (the importance bodies' `per_tree`, XF_SHAPE_TREE_IMPORTANCE), exported by name as
#: FM_BLOCK_TREE_IMPORTANCES (MEMBER_BLOCK_FAMILY 64 + 36: trees x features float32). Set by a Bagging's batched
#: forest only (ensemble/ensemble_member.mojo `_fit_bag_batched`): its member trees' feature_importances_
#: (ensemble/meta_admit_result.mojo `_batched_trees`)
#: (lane w694) WAS 64 + 25 = 89, inside RandomTreesEmbedding's forest_ blocks (FM_BLOCK_RTE_FOREST + 0 .. 6 = 85 .. 91,
#: which `_export` tests first): once every fit's walk held the per-tree importances (lane w610a), an embedding's walk
#: exported its _quesval words (FM_BLOCK_RTE_FOREST + 4, one a node) under this number and its restore was refused
#: ("the per-tree importances block holds 44 values for 4 trees x 3 features"). 100 is above every forest block of
#: one word (the node moments 98, the accumulator 99) and below the tree_ items (64 + 40 ..).
comptime FM_FLAG_TREE_IMPORTANCE = 4503599627370496   # 2^52
comptime FM_BLOCK_TREE_IMPORTANCES = 100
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
#: (lane w520-s4a) tree_'s NODE MOMENTS: float64 nodes x 4 [rows, W, sum w y, sum w y^2] (ensemble/forest_export_binding_impl.mojo
#: `forest_export_node_moments`: the rows every node saw, a leaf's weight and a regression leaf's dequantized label sum and
#: second moment, written by the export's node loop from the leaf pass's words), kept by every fit and saved in the model
#: file; MEMBER_BLOCK_FAMILY 64 + 34. (lane w702) A regressor fitted on t >= 2 targets: nodes x (2 + 2 t), [rows, W] then
#: [sum w y, sum w y^2] a target in target order (`forest_export_target_moments`). A state imported from a file written before them holds none (tree_ refused).
comptime FM_BLOCK_NODE_MOMENTS = 98
#: (audit w665a) THE IMPORTANCE ACCUMULATOR: the forest's unnormalized feature-importance sum over its trees in tree
#: order, float64 1 x features holding the soft binary64 words (ensemble/forest_importance_body.mojo
#: `forest_importances_fold`), formed at the first importances read; the index walk's last block when held, and saved
#: in the model file (`importance_accumulator`, optional on read), so a saved, loaded or set_params-carried forest
#: grows by a warm fit with feature_importances_ over every tree (ensemble/forest_member_run.mojo THE WARM START).
#: MEMBER_BLOCK_FAMILY 64 + 35.
comptime FM_BLOCK_IMP_ACC = 99
#: (lane w1101) THE MISSING SIDES: one byte a node (uint8 1 x nodes), 1 when a missing value (a NaN in X) goes to the
#: node's LEFT child, 0 for the right child and for a leaf (ensemble/missing_side.mojo, ensemble/forest_missing.mojo:
#: the side the split search scored the node's missing rows on, or, for a node that held none in its split column, the
#: child with more training rows: scikit-learn's `tree_.missing_go_to_left`). Stored by a fit whose data held a NaN
#: (ensemble/forest_member_run.mojo `_store_export`) and imported; in the index walk when held (after the node moments)
#: and saved in the model file (`missing_go_to_left`, optional on read). A state without it (every other fit, a file
#: written before the block) sends a missing value by its nodes' row counts, the same rule, made when one is met.
#: MEMBER_BLOCK_FAMILY 64 + 39: above RandomTreesEmbedding's forest_ blocks and below the tree_ items (64 + 40 ..).
comptime FM_BLOCK_MISSING_LEFT = 103


# (lane w520-s4a) moved here unchanged from ensemble/forest_member_run.mojo (which imports it back), so the GBDT
# member's estimators_ (gbdt/gbdt_member.mojo) builds its decision-tree states with this one body without importing
# the forest member. The capacity hint is FM_HEAD (13, core/member_admit_words.mojo) + 3 slots x 3 words.
def fm_saved_words(kind_word: Float64, et: Bool, groves: Bool) -> List[Float64]:
    """MEMBER_OP_NEW words of a state that only IMPORTS a saved forest and predicts (a state reads its parameter
    slots only at FIT): `kind_word` (0 / 1 a classifier / regressor), the layout, unread
    fit settings, the identical tier (word 8 = 0; a fast caller sets it), the engine (word 9), no importance or
    out-of-bag fit, three empty parameter slots. Lane M-TREES, pass 3: THE ONE BODY of the Python door's
    bindings/forest_member_common_boundary_door.mojo `forest_member_saved_words` (word for word), in core so the C
    library's import constructors (<Class>.from_arrays, a loaded forest archive: lane S1's
    `mojolearn_model_load`) build the same state; the door switches to this function in the Python pass. Once per
    import."""
    var slots = 3
    var words = List[Float64](capacity=13 + 3 * slots)
    words.append(kind_word)
    words.append(1.0 if et else 0.0)
    words.append(-1.0)
    for _ in range(6):  # small-loop(words 3 .. 8: the unread fit settings and the identical tier)
        words.append(0.0)
    words.append(1.0 if groves else 0.0)
    words.append(0.0)  # word 10 (FM_WORD_IMPORTANCES)
    words.append(0.0)  # word 11 (FM_WORD_OOB)
    words.append(Float64(slots))  # word 12 (FM_WORD_SLOTS)
    for _ in range(slots):  # small-loop(slots): the three unread parameter slots
        words.append(0.0)
        words.append(0.0)
        words.append(1.0)
    return words^
