# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MISSING VALUES IN THE RANDOM-THRESHOLD TREES (lane w1101b): the words every column shares.

scikit-learn 1.9.1's rule for its random splitter (`sklearn/tree/_splitter.pyx` `node_split_random`, :607-:700;
`_partitioner.pyx` `find_min_max` :129-:167 and `partition_samples` :217-:246), restated in this builder's terms:

  * THE RANGE of a (node, feature) is the minimum and maximum of the node's NON-missing values, with the missing rows
    counted beside them (`find_min_max`). The range pass has always answered that
    (kernels/builder_kernels_impl.mojo `node_feature_range_kernel`, `node_feature_min_max`).
  * A FEATURE IS CONSTANT on a node, and not a candidate, when every row is missing, or when no row is missing and the
    maximum is within FEATURE_THRESHOLD of the minimum (`:613-:618`). A feature of one non-missing value AND missing
    rows is NOT constant: its threshold is that value, the numbers go left, and the candidate stands only when the
    missing rows go right (`node_feature_is_constant`, unchanged).
  * THE THRESHOLD is drawn uniformly between those two extremes, and a draw that lands on the maximum is the minimum
    (`:633-:654`): the draw every fit makes (`draw_threshold_device`), unchanged.
  * THE SIDE. "If there are missing values, then we randomly make all missing values go to the right or left"
    (`:639-:649`, `missing_go_to_left = rand_int(0, 2, random_state)`): ONE side for all the node's missing rows of
    that feature, drawn after the threshold. The edge case of the best splitter (the missing rows alone on the right
    at an infinite threshold) is not tried: "this would indicate a threshold outside of the observed range" (`:643`).
  * THE PARTITION sends a missing row to the drawn side and every other row by `value <= threshold` (`:236-:239`);
    the candidate is then judged as any other (min_samples_leaf on the two row counts, the weights, the criterion).
  * THE STORED SIDE of the winning split (`:693-:700`): the drawn side when the node held a missing row in the split's
    feature, and when it held none the child with MORE training rows (`missing_go_to_left = n_left > n_right`; a tie
    goes right).

OUR DRAW. Every draw of this builder is a pure function of (seed, tree, node, feature) (`key_for`), never a stream, so
the side is too: the SECOND draw of the cell's own generator, the one whose first draw is the cell's threshold
(scikit-learn's order: threshold, then side), its top bit. A cell draws the same threshold with and without missing
rows; the side is read only where a missing row is (`et_missing_value`, `et_goes_left`) and where a node is made
(`et_missing_side`). Same words on every vendor and the host column: integer arithmetic of the one generator.

HOW THE UNCHANGED COMPARE READS IT. The score pass tests `v <= threshold`. In its MISSING instantiation a missing `v` is
first replaced by the word that takes the drawn side under that same test: the threshold itself (left) or +infinity
(right), so no pass depends on how a backend compares a NaN.

No GPU import and no state: the device kernels and the host column call the same bodies."""
from std.math import inf
from ensemble.missing_side import missing_is
from extratrees.checks.pcg_rng import SplitKey


@always_inline
def et_missing_left(key: SplitKey) -> Bool:
    """THE SIDE of a (tree, node, feature) cell's missing rows: True when they go left. The cell's second draw (the
    first is its threshold, `draw_threshold_device`), top bit."""
    var gen = key.generator()
    _ = gen.next_float()
    return (gen.next_u32() >> UInt32(31)) != UInt32(0)


@always_inline
def et_missing_value(key: SplitKey, threshold: Float32) -> Float32:
    """The word a MISSING value of the cell is compared as, so that `word <= threshold` answers the drawn side: the
    threshold itself (left) or +infinity (right; the threshold is finite)."""
    if et_missing_left(key):
        return threshold
    return inf[DType.float32]()


@always_inline
def et_goes_left(value: Float32, threshold: Float32, missing_left: Bool) -> Bool:
    """THE PARTITION RULE of a fit with missing values: a missing value by the cell's drawn side (`et_missing_left`,
    drawn once for the node by the caller), every other value by `value <= threshold`. The host column's; the device
    partition reads the same side from the split's word (kernels/partition_multiblock.mojo `_goes_left_missing`)."""
    if missing_is(value):
        return missing_left
    return value <= threshold


@always_inline
def et_missing_side(seen: Bool, key: SplitKey, n_left: Int, n_right: Int) -> UInt8:
    """A split node's stored byte (1: a missing value goes to the left child): the drawn side when the node held a
    missing row in its split feature (`seen`), else the child with more training rows (a tie: right)."""
    var left = n_left > n_right
    if seen:
        left = et_missing_left(key)
    return UInt8(1) if left else UInt8(0)
