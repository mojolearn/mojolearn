# SPDX-License-Identifier: Apache-2.0
"""The split constraints of one fit as one request string, and back.

`GradientBoosting(monotone_constraints=, interaction_constraints=,
reg_alpha=, max_delta_step=, monotone_penalty=)` reach the fit as ONE extra
option string of the fit request (`GbdtFitArgs.strs[8]`; a fit that sets
none of them sends no ninth string and reads nothing here). The door writes
the string once per fit (`split_constraints_text`), each image reads it once
per fit (`split_constraints_of_text`): the device image in
`gbdt/mojolearn_gbdt_run.mojo`, the host image in
`gbdt/mojolearn_gbdt_host_run.mojo`. One body for both, so the two columns
build the same `TSplitConstraints` from the same bytes.

THE FORMAT is decimal integers separated by one space:

    1 A D P L M (feature sign){M} G (size feature{size}){G}

    1   the format version
    A   reg_alpha, the decimal of its Float64 bits (a parsed decimal float
        is not exact; the fold_len_multiplier string does the same)
    D   max_delta_step, likewise
    P   monotone_penalty, likewise
    L   the length of a monotone_constraints given by POSITION (a list, a
        tuple or XGBoost's "(1,0,-1)" string): it must equal the fit's
        feature count. -1 when the constraints were given by feature (a
        dict), which names only some features.
    M   the number of (feature, sign) pairs that follow; sign is 1 or -1
        (zeros are not sent)
    G   the number of interaction groups; each is its size and its features

Features are the caller's column indices. No launch, no device state, no
Python; a few dozen integers once per fit, so there is nothing to split
across cores.
"""
from gbdt.methods.greedy_subsets_searcher.structure_searcher_options import (
    TSplitConstraints,
)

from std.memory import bitcast
from gbdt.options.split_constraints_request import SPLIT_CONSTRAINTS_TEXT_VERSION


def _float_of_bits(word: Int) -> Float64:
    return bitcast[DType.float64](UInt64(word))


def split_constraints_of_text(text: String, n_features: Int) raises -> TSplitConstraints:
    """The fit's `TSplitConstraints` from its request string, over
    `n_features` input features. Refuses, by name, a string that is not this
    format, a by-position monotone_constraints whose length is not the
    feature count, and a feature index outside the data."""
    var words = text.split(" ")
    var count = len(words)
    if count < 7:
        raise Error("gbdt_fit: the split-constraints string is too short")
    var values = List[Int](capacity=count)
    for k in range(count):  # driver-loop: over the request's integers (once per fit)
        values.append(Int(String(words[k])))
    if values[0] != SPLIT_CONSTRAINTS_TEXT_VERSION:
        raise Error(
            String("gbdt_fit: unknown split-constraints format ")
            + String(values[0])
        )
    var spec = TSplitConstraints()
    spec.reg_alpha = Float32(_float_of_bits(values[1]))
    spec.max_delta_step = Float32(_float_of_bits(values[2]))
    spec.monotone_penalty = Float32(_float_of_bits(values[3]))
    var listed = values[4]
    var pairs = values[5]
    var at = 6
    if pairs < 0 or at + 2 * pairs >= count:
        raise Error("gbdt_fit: the split-constraints string ends early")
    if listed >= 0 and listed != n_features:
        raise Error(
            String("monotone_constraints holds ")
            + String(listed)
            + " entries for "
            + String(n_features)
            + " features"
        )
    if pairs > 0:
        spec.monotone = List[Int32](length=n_features, fill=Int32(0))
    for _ in range(pairs):  # driver-loop: over the constrained features (once per fit)
        var feature = values[at]
        var sign = values[at + 1]
        at += 2
        if feature < 0 or feature >= n_features:
            raise Error(
                String("monotone_constraints names feature ")
                + String(feature)
                + ", outside the data's "
                + String(n_features)
                + " features"
            )
        if sign != 1 and sign != -1:
            raise Error("monotone_constraints entries must be -1, 0 or 1")
        spec.monotone[feature] = Int32(sign)
    var groups = values[at]
    at += 1
    if groups < 0:
        raise Error("gbdt_fit: the split-constraints string is malformed")
    if groups > 0:
        spec.group_offsets.append(0)
    for _ in range(groups):  # driver-loop: over the interaction groups (once per fit)
        if at >= count:
            raise Error("gbdt_fit: the split-constraints string ends early")
        var size = values[at]
        at += 1
        if size < 0 or at + size > count:
            raise Error("gbdt_fit: the split-constraints string ends early")
        for _ in range(size):  # driver-loop: over one group's features
            var feature = values[at]
            at += 1
            if feature < 0 or feature >= n_features:
                raise Error(
                    String("interaction_constraints names feature ")
                    + String(feature)
                    + ", outside the data's "
                    + String(n_features)
                    + " features"
                )
            spec.group_features.append(feature)
        spec.group_offsets.append(len(spec.group_features))
    if at != count:
        raise Error("gbdt_fit: the split-constraints string has trailing values")
    return spec^


def split_constraints_on_columns(
    spec: TSplitConstraints, column_feature: List[Int], n_features: Int
) raises -> TSplitConstraints:
    """`spec`, given over the caller's `n_features` input features, over the
    learner's columns: `column_feature[c]` is the input feature column `c`
    bins (a numeric or a one-hot column), or -1 for a column that is a
    target statistic of categorical features (a CTR column). Called once per
    constrained fit by both columns (`gbdt/train.mojo`, the host fit).

    A fit without CTR columns has one column per feature in feature order,
    and the result is the spec itself. With CTR columns:
    - a monotone sign on a feature that has no column of its own (a
      CTR-encoded categorical feature) is refused by name: its columns are
      target statistics, on which a direction of the category has no
      meaning. (Neither XGBoost nor LightGBM documents a refusal for
      categorical features; XGBoost applies the sign to its categorical
      splits, which is what a ONE-HOT column does here: its sign moves
      with it and the score reads it, `leafwise_score_body` rule 6.)
    - the other signs move to their columns, and CTR columns are free;
    - interaction_constraints are refused when a CTR column exists: it is
      not one input feature's, so a group cannot say whether it may be
      used (one-hot encode the categorical columns, `one_hot_features`, to
      constrain them). When every column bins one feature but in another
      order, the groups move to the columns as the signs do.
    reg_alpha, max_delta_step and monotone_penalty do not name features."""
    var n_columns = len(column_feature)
    if not spec.shapes_tree():
        return spec.copy()
    var column_of = List[Int](length=n_features, fill=-1)
    var plain = n_columns == n_features
    for c in range(n_columns):  # driver-loop: over the learner's columns (once per constrained fit)
        var f = column_feature[c]
        if f != c:
            plain = False
        if f >= 0 and f < n_features:
            column_of[f] = c
    if plain:
        return spec.copy()
    var has_ctr = False
    for c in range(n_columns):  # driver-loop: over the learner's columns (once per constrained fit)
        if column_feature[c] < 0 or column_feature[c] >= n_features:
            has_ctr = True
    if spec.group_count() > 0 and has_ctr:
        raise Error(
            "interaction_constraints with categorical features encoded as"
            " target statistics (CTR) are not supported: a CTR column is not"
            " one input feature's; list the categorical columns in"
            " one_hot_features"
        )
    var moved = TSplitConstraints()
    moved.reg_alpha = spec.reg_alpha
    moved.max_delta_step = spec.max_delta_step
    moved.monotone_penalty = spec.monotone_penalty
    # the groups, over columns: every column bins one input feature here
    # (no CTR column), in another order than the features'
    if spec.group_count() > 0:
        moved.group_offsets.append(0)
        for g in range(spec.group_count()):  # driver-loop: over the interaction groups (once per constrained fit)
            for k in range(spec.group_offsets[g], spec.group_offsets[g + 1]):  # driver-loop: over one group's features
                var gf = spec.group_features[k]
                if gf >= 0 and gf < n_features and column_of[gf] >= 0:
                    moved.group_features.append(column_of[gf])
            moved.group_offsets.append(len(moved.group_features))
    if not spec.has_monotone():
        return moved^
    moved.monotone = List[Int32](length=n_columns, fill=Int32(0))
    for f in range(len(spec.monotone)):  # driver-loop: over the input features (once per constrained fit)
        if spec.monotone[f] == Int32(0):
            continue
        if f >= n_features or column_of[f] < 0:
            raise Error(
                String("monotone_constraints: feature ") + String(f)
                + " is a categorical feature encoded as target statistics"
                " (CTR), on which a direction has no meaning; list it in"
                " one_hot_features to constrain it"
            )
        moved.monotone[column_of[f]] = spec.monotone[f]
    return moved^
