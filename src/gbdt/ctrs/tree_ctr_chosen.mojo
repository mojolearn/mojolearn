# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What the trees of a tree-CTR fit chose, and the model section built from
it: the ONE statement both columns use.

The device fit (`gbdt/methods/tree_ctr_search.mojo`) and the host column
(`gbdt/host/gbdt_oracle_tree_ctr.mojo`) each grow their trees their own way
(launches there, host passes here) and each record the same three things:

  a MAP ENTRY per combination first chosen (`TreeCtrMapEntry`): its members
  in the order the fit added them, its map, the learn pool's counts per
  group;
  an ACCEPTED entry per model column (`TreeCtrAccepted`): a map, a config,
  the estimation order, the borders it won under;
  per tree, the accepted entry of each persist slot it used.

`tree_ctr_members` names a combination's members, `tree_ctr_assemble` turns
the record into the model's section. Both are integer bookkeeping over model
structure (maps, columns, members): no row is touched here, so there is
nothing to split across workers, and the two columns arrive at the same
section because they call the same code.

GPU-free: no device import.
"""

from gbdt.ctrs.ctr import TCtrConfig
from gbdt.ctrs.tree_ctr import TreeCtrSplit, TreeCtrTensor
from gbdt.models.combination_map import (
    TCombinationCtrs,
    TCombinationMap,
    TCombinationMember,
    combination_cat_member,
    combination_ctr_tables_from_counts,
    combination_float_member,
    combination_one_hot_member,
)


struct TreeCtrMapEntry(Copyable, Movable):
    """One combination the trees chose: its members as the fit added them
    (the base tensor's categorical features, then its splits, then the
    candidate's categorical feature), its map, and the learn pool's counts
    per group (and per group and target class when a Borders config
    exists)."""

    var cats: List[Int]
    var splits: List[TreeCtrSplit]
    var candidate: Int
    var cmap: TCombinationMap
    var counts: List[Int]
    var histogram: List[Int]

    def __init__(
        out self,
        var cats: List[Int],
        var splits: List[TreeCtrSplit],
        candidate: Int,
        var cmap: TCombinationMap,
        var counts: List[Int],
        var histogram: List[Int],
    ):
        self.cats = cats^
        self.splits = splits^
        self.candidate = candidate
        self.cmap = cmap^
        self.counts = counts^
        self.histogram = histogram^

    def has_members(self, base: TreeCtrTensor, candidate: Int) -> Bool:
        if self.candidate != candidate:
            return False
        if len(self.cats) != len(base.cats):
            return False
        if len(self.splits) != len(base.splits):
            return False
        for i in range(len(self.cats)):  # small-loop(cats: members of one combination): compares member ids
            if self.cats[i] != base.cats[i]:
                return False
        for i in range(len(self.splits)):  # small-loop(splits: members of one combination): compares member ids
            ref a = self.splits[i]
            ref b = base.splits[i]
            if a.feature != b.feature or a.bin != b.bin or (
                a.take_bin != b.take_bin
            ):
                return False
        return True


struct TreeCtrAccepted(Copyable, Movable):
    """One tree-CTR model column: a map, a config, the estimation order its
    training column was taken in (0 for a permutation-independent config)
    and the borders it won under."""

    var map_ordinal: Int
    var config: Int
    var order: Int
    var borders: List[Float32]

    def __init__(
        out self,
        map_ordinal: Int,
        config: Int,
        order: Int,
        var borders: List[Float32],
    ):
        self.map_ordinal = map_ordinal
        self.config = config
        self.order = order
        self.borders = borders^


struct TreeCtrModelSection(Movable):
    """What `tree_ctr_assemble` hands the fit: the model's tree-CTR section,
    the borders of its columns in column order, and each accepted entry's
    model column."""

    var ctrs: TCombinationCtrs
    var borders: List[List[Float32]]
    var column_of: List[Int]

    def __init__(
        out self,
        var ctrs: TCombinationCtrs,
        var borders: List[List[Float32]],
        var column_of: List[Int],
    ):
        self.ctrs = ctrs^
        self.borders = borders^
        self.column_of = column_of^


def tree_ctr_find_map(
    maps: List[TreeCtrMapEntry], base: TreeCtrTensor, candidate: Int
) -> Int:
    """The entry of (base tensor, candidate raw feature), or -1."""
    for m in range(len(maps)):  # small-loop(maps: combinations the trees chose): finds one combination
        if maps[m].has_members(base, candidate):
            return m
    return -1


def tree_ctr_find_accepted(
    accepted: List[TreeCtrAccepted], map_ordinal: Int, config: Int, order: Int
) -> Int:
    """The model column entry of (map, config, order), or -1."""
    for i in range(len(accepted)):  # small-loop(accepted: tree-CTR model columns): finds one column
        ref e = accepted[i]
        if e.map_ordinal == map_ordinal and e.config == config and (
            e.order == order
        ):
            return i
    return -1


def tree_ctr_statistic_used(
    maps: List[TreeCtrMapEntry],
    accepted: List[TreeCtrAccepted],
    configs: List[TCtrConfig],
    base: TreeCtrTensor,
    candidate: Int,
    config: Int,
) -> Bool:
    """(lane w1089f) Whether a tree has split on the statistic of `config`'s
    kind over the combination (base tensor, candidate raw feature): the same
    members, in whatever order the trees met them, under any prior or target
    border. Read by a fit that gives model_size_reg
    (`gbdt/methods/model_size_reg.mojo`), once a candidate a level: a loop
    over the combinations the trees chose."""
    for i in range(len(accepted)):  # small-loop(accepted: tree-CTR model columns): finds one statistic
        if configs[accepted[i].config].ctr_type != configs[config].ctr_type:
            continue
        ref entry = maps[accepted[i].map_ordinal]
        if len(entry.cats) != len(base.cats) or len(entry.splits) != len(base.splits):
            continue
        # a combination holds a feature once, so as many members and each of
        # this one's in the entry is the same set
        var same = entry.candidate == candidate
        for j in range(len(entry.cats)):  # small-loop(cats: members of one combination)
            if entry.cats[j] == candidate:
                same = True
        for j in range(len(base.cats)):  # small-loop(cats: members of one combination)
            var held = entry.candidate == base.cats[j]
            for q in range(len(entry.cats)):  # small-loop(cats: members of one combination)
                if entry.cats[q] == base.cats[j]:
                    held = True
            if not held:
                same = False
        for j in range(len(base.splits)):  # small-loop(splits: members of one combination; both lists ascend)
            ref a = entry.splits[j]
            ref b = base.splits[j]
            if a.feature != b.feature or a.bin != b.bin or a.take_bin != b.take_bin:
                same = False
        if same:
            return True
    return False


def tree_ctr_level_sizes(
    maps: List[TreeCtrMapEntry],
    accepted: List[TreeCtrAccepted],
    configs: List[TCtrConfig],
    cat_features: List[Int],
    base: TreeCtrTensor,
    slot_live: List[Bool],
    cand_unique: List[Int],
    max_depth: Int,
    persist_accept: List[Int],
    mut slot_unique: List[Int],
    mut slot_used: List[Bool],
):
    """(lane w1089f) What `TModelSizeReg.stage_combined_level` reads of the
    level about to be searched, one body of both columns: per combination
    slot (the `max_depth` persist slots, then the candidate slots) its
    distinct values, 0 where it holds no column, and whether its statistic is
    used. A held persist slot is a statistic this tree split on. `base` is
    the tensor the level's candidates extend, `cand_unique[k]` the groups of
    `base` extended by categorical feature `k`. Once a level of such a fit;
    loops over model structure."""
    var n_cfg = len(configs)
    slot_unique.clear()
    slot_used.clear()
    for j in range(max_depth):  # driver-loop: over the persist slots (tree levels)
        if j < len(persist_accept):
            slot_unique.append(maps[accepted[persist_accept[j]].map_ordinal].cmap.groups())
            slot_used.append(True)
        else:
            slot_unique.append(0)
            slot_used.append(False)
    for s in range(len(slot_live)):  # driver-loop: over the candidate slots (features x configs)
        if not slot_live[s]:
            slot_unique.append(0)
            slot_used.append(False)
            continue
        var k = s // n_cfg
        slot_unique.append(cand_unique[k])
        slot_used.append(
            tree_ctr_statistic_used(maps, accepted, configs, base, cat_features[k], s - k * n_cfg)
        )


def tree_ctr_members(
    base: TreeCtrTensor,
    candidate: Int,
    column_raw: List[Int],
    column_borders: List[List[Float32]],
    column_nan_side: List[Int],
) raises -> List[TCombinationMember]:
    """The members of the combination (base tensor, candidate raw feature)
    in the order every builder adds them: the tensor's categorical features
    ascending, its splits ascending (a one-hot split as its category, a
    float split as the border VALUE and the side a NaN takes), then the
    candidate. `column_raw[c]` is the raw input feature layout column `c`
    reads (-1 for a CTR column)."""
    var members = List[TCombinationMember]()
    # driver-loop: over the tensor's categorical members
    for i in range(len(base.cats)):
        members.append(combination_cat_member(base.cats[i]))
    # driver-loop: over the tensor's split members
    for i in range(len(base.splits)):
        var split = base.splits[i]
        var column = split.feature
        if column < 0 or column >= len(column_raw):
            raise Error("tree CTR fit: a split member outside the base columns")
        var raw = column_raw[column]
        if raw < 0:
            raise Error("tree CTR fit: a split member on a CTR column")
        if split.take_bin:
            members.append(combination_one_hot_member(raw, split.bin))
        else:
            if split.bin < 0 or split.bin >= len(column_borders[column]):
                raise Error("tree CTR fit: a split member past its borders")
            members.append(
                combination_float_member(
                    raw, column_borders[column][split.bin],
                    column_nan_side[column],
                )
            )
    members.append(combination_cat_member(candidate))
    return members^


def tree_ctr_assemble(
    maps: List[TreeCtrMapEntry],
    accepted: List[TreeCtrAccepted],
    configs: List[TCtrConfig],
    n_base: Int,
    target_classes_count: Int,
    n_rows: Int,
) raises -> TreeCtrModelSection:
    """The model's tree-CTR section: the maps in the order they were first
    chosen, each followed by its columns, which fill the model's columns
    from `n_base` on."""
    var ctrs = TCombinationCtrs()
    var borders = List[List[Float32]]()
    var column_of = List[Int](length=len(accepted), fill=-1)
    var next = n_base
    # driver-loop: over the combinations the trees chose (model structure)
    for m in range(len(maps)):
        var cfgs = List[TCtrConfig]()
        var which = List[Int]()
        for a in range(len(accepted)):  # small-loop(accepted: tree-CTR model columns): groups the columns by map
            if accepted[a].map_ordinal == m:
                cfgs.append(configs[accepted[a].config])
                which.append(a)
        if len(which) == 0:
            raise Error("tree CTR fit: a combination without a column")
        ref entry = maps[m]
        var tables = combination_ctr_tables_from_counts(
            entry.counts, entry.histogram, entry.cmap.groups(), cfgs,
            target_classes_count, m, next, n_rows,
        )
        if len(tables) != len(which):
            raise Error("tree CTR fit: one table per chosen column")
        for i in range(len(which)):  # small-loop(which: columns of one map): records each column's place
            column_of[which[i]] = next + i
            borders.append(accepted[which[i]].borders.copy())
        next += len(which)
        ctrs.add(entry.cmap.copy(), tables^)
    return TreeCtrModelSection(ctrs^, borders^, column_of^)
