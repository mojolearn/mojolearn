# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TREES UNIT'S ANSWER TO THE FRONT'S SCHEMA-FINISH SEAM (lane untangle-front, 2026-12-09; asked by
capi/split/unit_trees.mojo `_seam`): the split form of core/seam_schema_finish.mojo sends DecisionTree's finish here
(core/seam_ids_front.mojo layout: addresses [words], ints [seam, kind]), answered with the direct call the single form
makes. Once per construction / set_params of a DecisionTree."""
from core.split_unit import split_int
from core.seam_ids_front import SEAM_FINISH_TREE
from xtrees.tree_schema import tree_schema_finish

comptime _WordsAt = MutPointer[List[Float64], MutUntrackedOrigin]


def front_seam_trees_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """True when `seam` is this unit's schema finish (answered); False otherwise."""
    if seam == SEAM_FINISH_TREE:
        tree_schema_finish(split_int(pp, np, 1), _WordsAt(unsafe_from_address=split_int(aa, na, 0))[])
        return True
    return False
