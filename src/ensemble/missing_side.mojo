# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MISSING VALUES IN THE TREES (lane w1101): the words every column shares.

scikit-learn 1.9.1's rule (`sklearn/ensemble/_forest.py`, RandomForestClassifier's docstring): "During training, the
tree grower learns at each split point whether samples with missing values should go to the left or right child, based
on the potential gain. When predicting, samples with missing values are assigned to the left or right child
consequently. If no missing values were encountered for a given feature during training, then samples with missing
values are mapped to whichever child has the most samples." (`sklearn/tree/_splitter.pyx:466-469`:
`missing_go_to_left = n_left > n_right` when the node saw none, a tie going right.)

A missing value is a NaN. It is told by its BITS (the exponent field all ones and a nonzero fraction), never by
`x != x`, which a device compiler may fold away; an infinity is refused before any of this runs, so on the paths that
read these words "exponent all ones" would do, but the full test costs the same.

THE CANDIDATE'S COLUMN WORD. A split search that saw missing rows scores every threshold twice, the missing rows'
statistics on the right and then on the left. The split record has one column word and no room for a side, so the
missing-aware search writes `4 * column + code` there:

    MISSING_SIDE_LEFT   0   the node's missing rows go left (they were scored there)
    MISSING_SIDE_RIGHT  1   the node's missing rows go right
    MISSING_SIDE_NONE   2   the node holds no missing row in this column

The split record's own total order (higher gain, then higher column word, then the threshold rules) therefore orders
two candidates of equal gain by column first and, within one column, RIGHT over LEFT: scikit-learn's tie between the
two sides (its right pass runs first and a later candidate wins only on a strictly larger improvement,
`_splitter.pyx:445`). A (node, column) either holds missing rows (codes 0 and 1) or none (code 2), never both.
The word is decoded where a tree node is made (`missing_column`, `missing_goes_left_bit`) and read by the partition
(`missing_goes_left`); the fitted model holds the true column and one bit a node.

No GPU import and no state: the device kernels, the host column and the forest member read the same bodies."""
from std.memory import bitcast

#: WHICH FITS TAKE A NaN, by the forest member's layout (ensemble/forest_member_run.mojo `_takes_missing`,
#: ensemble/missing_rows.mojo `member_takes_missing`): the RF layout (RandomForestClassifier / Regressor and
#: DecisionTreeClassifier / Regressor with splitter='best', the binned builder: one output or several, every criterion,
#: with or without sample weights or monotonic_cst, depth-wise or best-first, pruned or not), and (lane w1101b) the
#: ExtraTrees layout (ExtraTreesClassifier / Regressor, ExtraTreeClassifier / Regressor, DecisionTree* with
#: splitter='random', RandomTreesEmbedding): the random-threshold builder's missing-value form, the missing rows' side
#: drawn a (tree, node, feature) as scikit-learn's random splitter draws it (`_splitter.pyx:632-700`; extratrees/impl/
#: decisiontree/batched_levelalgo/missing_draw.mojo). Still refused in words by their image entries
#: (ensemble/nan_refusal.mojo RF_NAN_REFUSAL): a survival forest, and criterion='absolute_error' on the ExtraTrees
#: layout (its grower's drawn-threshold search has no missing-value form: extratrees/absolute_error_host.mojo).
comptime FOREST_MISSING_RF = True
comptime FOREST_MISSING_ET = True
#: the tail of every refusal of a NaN by a tree fit that takes none: the estimators that do
comptime FOREST_MISSING_TAKEN = (
    "the random forests, the extra-trees estimators and the decision trees (with every criterion but"
    " 'absolute_error' on a random-threshold tree), the bagging estimators over them and the"
    " histogram gradient boosting estimators take NaN as a missing value; otherwise impute the missing values"
    " (SimpleImputer) before this estimator"
)

comptime MISSING_SIDE_LEFT = 0
comptime MISSING_SIDE_RIGHT = 1
comptime MISSING_SIDE_NONE = 2
#: the threshold of "every non-missing value left": the largest finite float32. scikit-learn writes infinity there
#: ("because nan <= inf is false", `_splitter.pyx:453-455`); every finite x is <= this word too and a NaN is not, and
#: the model, its text forms and every reader keep finite thresholds
comptime MISSING_ALL_LEFT = Float32(3.4028234663852886e38)


@always_inline
def missing_is[dtype: DType](value: Scalar[dtype]) -> Bool:
    """Whether a float32 feature word is a missing value (a NaN), by its bits."""
    return (bitcast[DType.uint32](value.cast[DType.float32]()) & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000)


@always_inline
def missing_word(column: Int32, side: Int32) -> Int32:
    """The split record's column word of a candidate on `column` scored with the missing rows on `side`."""
    return column * Int32(4) + side


@always_inline
def missing_column(word: Int32) -> Int32:
    """The true column of a valid split record's column word (a word of -1, no split, is not asked)."""
    return word >> Int32(2)


@always_inline
def missing_side(word: Int32) -> Int32:
    return word & Int32(3)


#: A MISSING MODEL (lane w1101b): THE PREDICTION'S COLUMN WORD. A prediction whose rows hold a NaN reads the model in a
#: second form, made once per fitted state by the forest member (ensemble/forest_member_run.mojo `_twin`): the five
#: arrays as they are, but every SPLIT node's column word is `missing_word(column, side)`, side MISSING_SIDE_LEFT or
#: MISSING_SIDE_RIGHT from the state's missing sides (a leaf's word is as stored). Every prediction walk has a MISSING
#: compile-time instantiation that reads the column and the side out of that one word, the word it already loaded
#: (ensemble/forest_inference.mojo `reached_leaf`, ensemble/forest_host_groves.mojo, ensemble/decisiontree/
#: decisiontree.mojo `predict_one`, extratrees/impl/decisiontree/flatnode.mojo `predict_leaf`, xtrees/ops.mojo,
#: xtrees/ops_device.mojo); the rows are the caller's own, never copied or widened. Which form a call's model is in
#: crosses a forest image's entry as one word after the model's five addresses (`forest_model_missing`).


def missing_word_bound(features: Int) raises -> Int:
    """The bound a MISSING model's column WORDS are checked under by the unchanged model checks: a word is
    `4 * column + side`, so `0 <= word < 4 * features` is `0 <= column < features`."""
    if features > 536870911:
        raise Error("ValueError: mojolearn: a model of " + String(features) + " features has no missing-value "
            + "prediction form (its column words would pass Int32)")
    return 4 * features


@always_inline
def forest_model_missing(model: List[Int]) -> Bool:
    """Whether the model a forest image's entry was handed is a MISSING model: the word after its five array addresses
    (ensemble/forest_entry.mojo `_run` appends it from the request's optional last integer; absent: no)."""
    return len(model) > 5 and model[5] != 0


@always_inline
def missing_goes_left[dtype: DType](value: Scalar[dtype], threshold: Scalar[dtype], word: Int32) -> Bool:
    """THE PARTITION RULE of a missing-aware fit: `value <= threshold` goes left, and a missing value goes left when
    the split was scored with the missing rows there. One body for the count pass, the scan's load and the host
    column."""
    return value <= threshold or (missing_side(word) == Int32(MISSING_SIDE_LEFT) and missing_is(value))


@always_inline
def missing_goes_left_bit(word: Int32, n_left: Int, n_rows: Int) -> UInt8:
    """A new split node's stored bit: the side the search scored the missing rows on, and for a node that held none in
    its split column, the child with more training rows (a tie: right)."""
    var side = Int(missing_side(word))
    if side == MISSING_SIDE_LEFT:
        return UInt8(1)
    if side == MISSING_SIDE_RIGHT:
        return UInt8(0)
    return UInt8(1) if n_left > n_rows - n_left else UInt8(0)


@always_inline
def missing_alone_right(word: Int32, n_left: Int64, n_known: Int64) -> Bool:
    """Whether a candidate parts the node's missing rows, on the right, from all its other rows (`n_left` and
    `n_known` counted alike by the caller). Its threshold is then MISSING_ALL_LEFT, scikit-learn's infinity, not the
    middle one of the bins that part the node's rows alike: a value above every one the node saw goes with the
    numbers, never with the missing rows."""
    return missing_side(word) == Int32(MISSING_SIDE_RIGHT) and n_left == n_known
