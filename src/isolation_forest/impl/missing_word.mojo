# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MISSING SIDE OF AN ISOLATION TREE'S SPLIT, AS ONE WORD (lane w1101b).

scikit-learn 1.9.1's IsolationForest takes a NaN in X as a missing value (probe Q3 of
~/mojolearn-evidence/w1101/probes.txt: `IsolationForest(n_estimators=4, random_state=0).fit(X).score_samples(X)`
answers for an X with a NaN). Its trees are `ExtraTreeRegressor(splitter='random')`, so the rule is the random
splitter's (sklearn/tree/_splitter.pyx:607-700 `node_split_random`, sklearn/tree/_partitioner.pyx:129-167 and
:217-246): the threshold is drawn between the smallest and largest NON-missing value of the node, every missing row
of the node goes to ONE drawn side, and the node stores that side when it held a missing row in its split feature
and otherwise the child with more training rows (`n_left > n_right`).

THE WORD. A split node's feature word is `column + (code << 29)`: code 0 no side recorded (every forest fitted on
an X without a NaN, and every forest saved before this lane: the word is the column, as it always was), 1 a missing
value goes LEFT, 2 it goes RIGHT. A leaf's word is negative, as before. The compact saved form of
isolation_forest/forest_io.mojo carries these words in its `feature` block, so a forest fitted with missing values
saves and loads its sides with no new block; a forest holds a side at every split node or at none.

WHERE THE WORDS LIVE. The walk of an X without a NaN reads the model's plain feature words and runs the statements
it had. The walk of an X with a NaN (`traverse_global_tree[True]`, the host's `oracle_path_lengths_missing`) reads
the coded words: the model's own when its fit saw a NaN (`IsolationForestModel.node_marked`, `OracleForest.marked`),
else words made for the call from the forest itself, the larger child of each node (the builder keeps no row counts,
but a leaf's stored path length is `depth + c(rows)` and c is increasing, so a leaf's rows are read back from it:
impl/isolation_tree_builder.mojo `if_leaf_rows`, checks/if_oracle.mojo `oracle_missing_words`).

No device import here: the host column reads this file too."""
from std.memory import bitcast

comptime IF_SIDE_SHIFT: Int32 = 29
comptime IF_COLUMN_MASK: Int32 = 0x1FFFFFFF
comptime IF_SIDE_NONE: Int32 = 0
comptime IF_SIDE_LEFT: Int32 = 1
comptime IF_SIDE_RIGHT: Int32 = 2
#: one past the widest X a forest with missing sides addresses (the column shares its word with the two side bits)
comptime IF_MISSING_COLUMNS = 536870912


@always_inline
def if_missing_is(value: Float32) -> Bool:
    """Whether `value` is a NaN, read from its bits (never by a compare: Metal flushes compare operands, contract
    section 8 row 49)."""
    return (bitcast[DType.uint32](value) & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000)


@always_inline
def if_infinite_is(value: Float32) -> Bool:
    """Whether `value` is an infinity of either sign, by its bits."""
    return (bitcast[DType.uint32](value) & UInt32(0x7FFFFFFF)) == UInt32(0x7F800000)


@always_inline
def if_side_word(column: Int32, left: Bool) -> Int32:
    """A split node's coded word: `column` with the side a missing value takes."""
    var code = IF_SIDE_RIGHT
    if left:
        code = IF_SIDE_LEFT
    return column | (code << IF_SIDE_SHIFT)


@always_inline
def if_word_column(word: Int32) -> Int32:
    """The column of a split node's word (coded or plain; the word is not negative)."""
    return word & IF_COLUMN_MASK


@always_inline
def if_word_side(word: Int32) -> Int32:
    """The side code of a split node's word: IF_SIDE_NONE, IF_SIDE_LEFT or IF_SIDE_RIGHT (3 is no word of ours)."""
    return word >> IF_SIDE_SHIFT
