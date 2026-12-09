# SPDX-License-Identifier: Apache-2.0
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
