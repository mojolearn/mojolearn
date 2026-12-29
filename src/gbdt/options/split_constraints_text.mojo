# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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

    1   the format version; 2 is the same format for a fit grown by
        scikit-learn's bounded search (`TSplitConstraints.rows_rule`)
    A  reg_alpha, the decimal of its Float64 bits (a parsed decimal float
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

and, only from a format-1 request that sets one of them (lane w1074), three
more:

    T Q S

    T   monotone_constraints_method: 0 the word not given, 1 'intermediate',
        2 'advanced', 3 'basic' given by name (lane w1074c)
    Q   rsm, the decimal of its Float64 bits (1.0 where nothing is drawn)
    S   the fit's seed, which keys the draw

A format-1 string that ends after its groups is the method not given with no
draw: the string every other request has always sent.

and, only from a format-1 request that gives CatBoost's model_size_reg (lane
w1089d), one word more after those three:

    R   model_size_reg, the decimal of its Float64 bits (at least 0)

Format 3 (lane w1070) is format 2 followed by `S (feature count missing){S}`:
the S category-set columns of a HistGradientBoosting fit with
categorical_features, ascending, each with the categories its map holds and
its missing word (`TSplitConstraints.set_feature / set_count / set_missing`).
It never carries T Q S (such a fit takes neither word).

Features are the caller's column indices. No launch, no device state, no
Python; a few dozen integers once per fit, so there is nothing to split
across cores.
"""
from gbdt.methods.greedy_subsets_searcher.structure_searcher_options import (
    TSplitConstraints,
)

from std.memory import bitcast
from gbdt.options.split_constraints_request import (
    SPLIT_CONSTRAINTS_TEXT_ROWS_RULE, SPLIT_CONSTRAINTS_TEXT_SETS, SPLIT_CONSTRAINTS_TEXT_VERSION,
)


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
    if (
        values[0] != SPLIT_CONSTRAINTS_TEXT_VERSION
        and values[0] != SPLIT_CONSTRAINTS_TEXT_ROWS_RULE
        and values[0] != SPLIT_CONSTRAINTS_TEXT_SETS
    ):
        raise Error(
            String("gbdt_fit: unknown split-constraints format ")
            + String(values[0])
        )
    var spec = TSplitConstraints()
    var with_sets = values[0] == SPLIT_CONSTRAINTS_TEXT_SETS
    spec.rows_rule = values[0] == SPLIT_CONSTRAINTS_TEXT_ROWS_RULE or with_sets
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
    if with_sets:
        # (lane w1070) format 3: the fit's category-set columns, each with
        # its category count and its missing word, ascending
        if at >= count:
            raise Error("gbdt_fit: the split-constraints string ends early")
        var sets = values[at]
        at += 1
        # (no column: a boolean mask that selects none; the fit is then the
        # bounded search's over its ordered columns)
        if sets < 0 or at + 3 * sets > count:
            raise Error("gbdt_fit: the split-constraints string ends early")
        spec.categorical = True
        for _ in range(sets):  # driver-loop: over the category-set columns (once per fit)
            var feature = values[at]
            var categories = values[at + 1]
            var missing = values[at + 2]
            at += 3
            if feature < 0 or feature >= n_features:
                raise Error(
                    String("categorical_features names feature ")
                    + String(feature)
                    + ", outside the data's "
                    + String(n_features)
                    + " features"
                )
            if missing >= categories or missing < -categories - 1:
                raise Error("gbdt_fit: a category-set column's missing word is outside its categories")
            spec.set_feature.append(feature)
            spec.set_count.append(categories)
            spec.set_missing.append(Int32(missing))
    elif at + 3 == count or at + 4 == count:
        # (lane w1074) T Q S (the module note): once per fit
        var method = values[at]
        if method < 0 or method > 3:
            raise Error("gbdt_fit: unknown monotone_constraints_method code " + String(method))
        spec.monotone_method = method
        spec.rsm = _float_of_bits(values[at + 1])
        if not (spec.rsm > 0.0 and spec.rsm <= 1.0):
            raise Error("rsm must be a number in (0, 1]")
        spec.draw_seed = UInt64(values[at + 2])
        at += 3
        if at + 1 == count:
            # (lane w1089d) R: CatBoost's model_size_reg, from a request
            # that gives it
            spec.size_reg = _float_of_bits(values[at])
            if not (spec.size_reg >= 0.0 and spec.size_reg <= 1.0e30):
                raise Error("model_size_reg must be a finite number of at least 0")
            spec.sized = True
            at += 1
    if at != count:
        raise Error("gbdt_fit: the split-constraints string has trailing values")
    return spec^


def _ctr_groups_on_columns(
    spec: TSplitConstraints,
    column_feature: List[Int],
    n_features: Int,
    ctr_column: List[Int],
    ctr_feature: List[Int],
    mut moved: TSplitConstraints,
) raises:
    """The interaction groups of `spec` (over input features) over the
    learner's columns when CTR columns exist (`split_constraints_on_columns`
    states the rule). Once per constrained fit, over the columns, groups and
    features (model structure), never over rows."""
    var n_columns = len(column_feature)
    if len(ctr_column) != len(ctr_feature):
        raise Error("gbdt_fit: the CTR column sources do not pair up")
    # the source feature of every column: its own input feature, or the
    # categorical feature of a CTR column; -1 for none
    var source = List[Int](length=n_columns, fill=-1)
    for c in range(n_columns):  # driver-loop: over the learner's columns (once per constrained fit)
        var f = column_feature[c]
        if f >= 0 and f < n_features:
            source[c] = f
    for k in range(len(ctr_column)):  # driver-loop: over the CTR columns (once per constrained fit)
        var c = ctr_column[k]
        var f = ctr_feature[k]
        if c < 0 or c >= n_columns or f < 0 or f >= n_features:
            raise Error("gbdt_fit: a CTR column source is outside the data")
        if column_feature[c] < 0:
            source[c] = f
    for c in range(n_columns):  # driver-loop: over the learner's columns (once per constrained fit)
        if source[c] < 0:
            raise Error(
                "interaction_constraints with feature combinations"
                " (max_ctr_complexity above 1, tree CTRs) are not supported:"
                " a combination column is not one input feature's; set"
                " max_ctr_complexity=1"
            )
    # each feature's columns, in column order (CSR over features)
    var first = List[Int](length=n_features + 1, fill=0)
    for c in range(n_columns):  # driver-loop: over the learner's columns (once per constrained fit)
        first[source[c] + 1] += 1
    for f in range(n_features):  # driver-loop: over the input features (once per constrained fit)
        first[f + 1] += first[f]
    var fill = first.copy()
    var cols = List[Int](length=n_columns, fill=0)
    for c in range(n_columns):  # driver-loop: over the learner's columns (once per constrained fit)
        cols[fill[source[c]]] = c
        fill[source[c]] += 1
    moved.group_offsets.append(0)
    for g in range(spec.group_count()):  # driver-loop: over the interaction groups (once per constrained fit)
        for k in range(spec.group_offsets[g], spec.group_offsets[g + 1]):  # driver-loop: over one group's features
            var gf = spec.group_features[k]
            if gf >= 0 and gf < n_features:
                for q in range(first[gf], first[gf + 1]):  # driver-loop: over one feature's columns
                    moved.group_features.append(cols[q])
        moved.group_offsets.append(len(moved.group_features))
    # a feature with several columns (its CTR columns): one group of its
    # own, so that its path keeps its sibling columns (the union rule adds
    # a group's columns below a split on any of them)
    for f in range(n_features):  # driver-loop: over the input features (once per constrained fit)
        if first[f + 1] - first[f] > 1:
            for q in range(first[f], first[f + 1]):  # driver-loop: over one feature's columns
                moved.group_features.append(cols[q])
            moved.group_offsets.append(len(moved.group_features))


def split_constraints_on_columns(
    spec: TSplitConstraints,
    column_feature: List[Int],
    n_features: Int,
    ctr_column: List[Int],
    ctr_feature: List[Int],
) raises -> TSplitConstraints:
    """`spec`, given over the caller's `n_features` input features, over the
    learner's columns: `column_feature[c]` is the input feature column `c`
    bins (a numeric or a one-hot column), or -1 for a column that is a
    target statistic of categorical features (a CTR column) or a tree-CTR
    slot. `ctr_column[k]` is a CTR column and `ctr_feature[k]` the ONE
    categorical feature whose target statistic it is (the simple CTRs: a
    fit on Depthwise or Lossguide, the only growers that take constraints,
    builds no feature combinations; `max_ctr_complexity > 1` is refused
    there). Called once per constrained fit by both columns
    (`gbdt/train.mojo`, the host fit).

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
    - interaction_constraints name SOURCE features (lane gbdt-gaps-1): a
      CTR column stands for its categorical feature. Each group moves to
      the columns of its features (a CTR-encoded feature's every CTR
      column), and every feature with more than one column gets one more
      group of its own columns, so that a split on one of them puts the
      feature on the path and its sibling columns stay allowed below it.
      Under the union rule of `TAllowedRows` the column sets are then
      exactly the columns of the source-feature sets: a column is allowed
      where its feature is. A column with no source feature (a tree-CTR
      slot, a feature combination) is refused with groups, by name.
      When every column bins one feature but in another order, the groups
      move to the columns as the signs do.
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
    var moved = TSplitConstraints()
    moved.rows_rule = spec.rows_rule
    moved.categorical = spec.categorical
    # (lane w1070) the category-set columns move with their features; such a
    # fit has one column a feature in feature order (`plain`, above), so this
    # arm is reached only by a fit whose columns the caller ordered otherwise
    for k in range(len(spec.set_feature)):  # driver-loop: over the category-set columns (once per constrained fit)
        var sf = spec.set_feature[k]
        if sf < 0 or sf >= n_features or column_of[sf] < 0:
            raise Error(
                String("categorical feature ") + String(sf)
                + " has no column of its own in this fit"
            )
        moved.set_feature.append(column_of[sf])
        moved.set_count.append(spec.set_count[k])
        moved.set_missing.append(spec.set_missing[k])
    moved.reg_alpha = spec.reg_alpha
    moved.max_delta_step = spec.max_delta_step
    moved.monotone_penalty = spec.monotone_penalty
    moved.monotone_method = spec.monotone_method
    moved.rsm = spec.rsm
    moved.draw_seed = spec.draw_seed
    moved.sized = spec.sized
    moved.size_reg = spec.size_reg
    if spec.group_count() > 0 and has_ctr:
        _ctr_groups_on_columns(
            spec, column_feature, n_features, ctr_column, ctr_feature, moved
        )
    elif spec.group_count() > 0:
        # the groups, over columns: every column bins one input feature
        # here (no CTR column), in another order than the features'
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
