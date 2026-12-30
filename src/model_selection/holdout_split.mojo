# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOLD-OUT SPLIT of a fit that stops early (lane w698, 2026-12-22): the validation rows scikit-learn's
estimators set aside with `early_stopping` / `n_iter_no_change` and `validation_fraction`. One body for the gradient
boosting classes (gbdt/gbdt_member.mojo `_sk_fit_split`, whose draw this is), the SGD family (x_linear/sgd_member.mojo)
and the MLPs (training/mlp_member.mojo).

SIZES are scikit-learn's: ceil(validation_fraction * rows) held-out rows (ShuffleSplit / train_test_split's test_size),
the rest training rows; stratified (a classifier: StratifiedShuffleSplit), each class gives the training part its share
of the training rows by `_approximate_mode` (the floor of its proportional share, then one more row to the classes of
the largest remainders until the count is met) and the held-out part the rest. THE DRAW is Mojolearn's own: a
Fisher-Yates order of the rows by splitmix64 words of the seed (scikit-learn draws from NumPy's generator, and breaks
equal remainders at random; here the lower class code goes first). An integer function of (rows, counts, seed), so every
column holds out the same rows.

SERIAL BY NATURE: each Fisher-Yates swap reads the order the last one left; the other passes are one integer a row,
once per fit. No accelerator is touched and nothing here runs inside an epoch.
"""
from std.math import ceil
from core.splitmix64 import splitmix64_next
from checks.numerics import identical_mul64

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def holdout_count(fraction: Float64, rows: Int) -> Int:
    """ceil(fraction * rows): scikit-learn's `_validate_shuffle_split` of a float test_size."""
    return Int(ceil(identical_mul64(fraction, Float64(rows))))


def holdout_class_counts(counts: List[Int], rows: Int, n_val: Int) -> List[Int]:
    """The held-out rows of each class: its count less its training share, `_approximate_mode(counts, rows - n_val)`
    in exact integers (floor(count n_train / rows), then the largest remainders, the lower class code first)."""
    var k = len(counts)
    var n_train = rows - n_val
    var held = List[Int](length=k, fill=0)
    var rest = List[Int](length=k, fill=0)
    var given = 0
    for c in range(k):  # small-loop(classes)
        var share = counts[c] * n_train
        held[c] = counts[c] - share // rows
        rest[c] = share % rows
        given += share // rows
    while given < n_train:  # small-loop(fewer turns than classes: the floors miss less than one row a class)
        var best = 0
        for c in range(1, k):  # small-loop(classes)
            if rest[c] > rest[best]:
                best = c
        held[best] -= 1
        rest[best] = -1
        given += 1
    return held^


# THE PARTS OF `holdout_mask` (lane w1090e), its own statements in its order, for a caller whose class codes lie in a device
# slot (model_selection/holdout_there.mojo): the sizes' refusal, the classes' refusals and quotas from their COUNTS,
# and the draw, which reads no label. Such a caller counts the classes where the codes lie, gathers the codes there in the
# drawn order and walks the first of them on the host as `holdout_mask` does, to the last quota: the same rows held out.


def holdout_sizes_check(rows: Int, n_val: Int) raises:
    """scikit-learn's refusal of a split that leaves a part empty."""
    if n_val < 1 or n_val >= rows:
        raise Error("ValueError: With n_samples=" + String(rows) + ", a validation set of " + String(n_val)
            + " samples leaves the train set or the validation set empty. Adjust validation_fraction or the number "
            + "of samples.")


def holdout_codes_words(classes: Int) -> String:
    """The refusal of a class code outside the classes."""
    return "ValueError: the class codes of a fit are 0 .. " + String(classes - 1)


def holdout_quota(counts: List[Int], rows: Int, n_val: Int, sample: Bool = False) raises -> List[Int]:
    """The held-out rows of each class from the classes' row counts, after scikit-learn's refusals in its words (a class
    of one row, fewer training or held-out rows than classes); `sample`: `holdout_mask`'s. A few integers a class."""
    var classes = len(counts)
    var present = 0  # the classes y holds (a caller's fold may lack one of its codes, as np.unique would not see it)
    for c in range(classes):  # small-loop(classes)
        if counts[c] > 0:
            present += 1
        if counts[c] == 1 and not sample:
            raise Error("ValueError: The least populated classes in y have only 1 member, which is too few. The "
                + "minimum number of groups for any class cannot be less than 2.")
    if rows - n_val < present and not sample:
        raise Error("ValueError: The train_size = " + String(rows - n_val)
            + " should be greater or equal to the number of classes = " + String(present))
    if n_val < present and not sample:
        raise Error("ValueError: The test_size = " + String(n_val)
            + " should be greater or equal to the number of classes = " + String(present))
    var quota = holdout_class_counts(counts, rows, n_val)
    if sample:
        # each class's `_approximate_mode` share of the sample itself: its count less what a split of the other
        # rows would hold out
        var left = holdout_class_counts(counts, rows, rows - n_val)
        for c in range(classes):  # small-loop(classes)
            quota[c] = counts[c] - left[c]
    return quota^


def holdout_draw(rows: Int, seed: UInt64) -> List[Int]:
    """THE DRAW (module note): the Fisher-Yates order of the rows by splitmix64 words of the seed. It reads no label."""
    var order = List[Int](length=rows, fill=0)
    for i in range(rows):  # native data loop (the identity order, one write per row)
        order[i] = i
    var state = seed
    for i in range(rows - 1, 0, -1):  # native data loop (Fisher-Yates: serial by nature, one draw per row)
        var j = Int(splitmix64_next(state) % UInt64(i + 1))
        var swapped = order[i]
        order[i] = order[j]
        order[j] = swapped
    return order^


def holdout_mask(rows: Int, n_val: Int, codes: Int, classes: Int, seed: UInt64,
                 sample: Bool = False) raises -> List[UInt8]:
    """One word a row, 1 where it is held out: exactly `n_val` rows, stratified over the int32 class codes at `codes`
    (0 .. classes - 1; 0: plain, a regressor). scikit-learn's refusals in its words: no training row left, a class of
    one row, fewer training or held-out rows than classes. `sample` (lane w1068): the marked rows are a sample of `rows`
    and the others are not used (sklearn.utils.resample(replace=False, stratify=y)), which has no such class rule."""
    holdout_sizes_check(rows, n_val)
    var quota = List[Int]()
    if codes != 0:
        var labels = _I32P(unsafe_from_address=codes)
        var counts = List[Int](length=classes, fill=0)
        for i in range(rows):  # native data loop (one class count per row)
            var c = Int(labels[unsafe_offset=i])
            if c < 0 or c >= classes:
                raise Error(holdout_codes_words(classes))
            counts[c] += 1
        quota = holdout_quota(counts, rows, n_val, sample)
    var order = holdout_draw(rows, seed)
    var held = List[UInt8](length=rows, fill=0)
    if codes == 0:
        for t in range(n_val):  # native data loop (the first n_val rows of the drawn order)
            held[order[t]] = 1
        return held^
    var labels = _I32P(unsafe_from_address=codes)
    for t in range(rows):  # native data loop (the drawn order, one test per row)
        var r = order[t]
        var c = Int(labels[unsafe_offset=r])
        if quota[c] > 0:
            held[r] = 1
            quota[c] -= 1
    return held^


def holdout_order(held: List[UInt8], n_val: Int, dst: Int):
    """The split as ORDER WORDS at `dst` (len(held) int32): [the training rows ascending | the n_val held-out rows
    ascending]. One pass, a write a row."""
    var into = _I32P(unsafe_from_address=dst)
    var a = 0
    var b = len(held) - n_val
    for i in range(len(held)):  # native data loop (one integer per row, once per fit)
        if held[i] != 0:
            into[unsafe_offset=b] = Int32(i)
            b += 1
        else:
            into[unsafe_offset=a] = Int32(i)
            a += 1
