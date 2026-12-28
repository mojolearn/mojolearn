# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Native saved-model parsing and host-layout publication share the product
# text reader, including simple and tensor CTR schemas and both tree shapes.
from std.collections import Dict
from gbdt.models.model_text import load_model_text
from gbdt.models.ctr_value_table import column_plan
from gbdt.models.oblivious_model import BIN_SPLIT_TAKE_BIN, BIN_SPLIT_TAKE_SET, SET_SPLIT_WORDS
from gbdt.ctrs.ctr import ctr_type_name
from std.memory import bitcast

#: (lane w1070) THE HOST ARRAYS OF A MODEL WITH CATEGORY-SET NODES. The host walkers (gbdt/gbdt_host_predict.mojo,
#: gbdt/gbdt_importance.mojo, the device importances over the same arrays) read a model as parallel arrays of its
#: nodes: `split_feature`, `split_bin`, `split_take_bin`, the subtree sizes. A category-set node (scikit-learn's
#: `left_cat_bitset`; gbdt/models/oblivious_model.mojo `BIN_SPLIT_TAKE_SET`) holds `HOST_TAKE_SET` in `split_take_bin`,
#: and its `split_bin` word is the INDEX, in `split_bin` itself, of the first of its eight set words (their bits, as
#: int32), which sit after the last tree's records. So no array and no argument is added for them: a reader of the
#: records alone (`tree_offsets` ends at `n_splits`) never meets the tail, and a model without such a node holds none.
comptime HOST_TAKE_SET = 2


def host_set_tail_close(mut split_bin: List[Int32], split_take_bin: List[Int32], set_tail: List[UInt32],
                        records: Int):
    """Appends the set words gathered while the `records` node records were written (`set_tail`; each set node's
    `split_bin` holds its set's offset among them) after the records, and makes each set node's `split_bin` the index
    of its first word. Once per model read, by both readers of a model text (`host_archive_gbdt_text`,
    gbdt/host/gbdt_host_entries_impl.mojo `_parse_model`); nothing for a model without a category-set node."""
    if len(set_tail) == 0:
        return
    for rec in range(records):  # small-loop(the model's node records, once per model read)
        if split_take_bin[rec] == Int32(HOST_TAKE_SET):
            split_bin[rec] = Int32(records) + split_bin[rec]
    for k in range(len(set_tail)):  # small-loop(the model's set words, once per model read)
        split_bin.append(bitcast[DType.int32](set_tail[k]))


@fieldwise_init
struct HostArchiveGBDT(Copyable, Movable):
    var integers: Dict[String, List[Int32]]
    var floats: Dict[String, List[Float32]]
    var metadata: Dict[String, Int]
    var bias: Float64
    var bias_rest: List[Float64]  # output columns 1, 2, ...'s own starting points (`TAdditiveModel.bias_rest`)
    var non_symmetric: Bool


def _archive_i32(values: List[Int]) raises -> List[Int32]:
    var out = List[Int32]()
    for value in values:
        if value < -2147483648 or value > 2147483647:
            raise Error("saved GBDT host layout integer does not fit int32")
        out.append(Int32(value))
    if len(out) == 0:
        out.append(0)
    return out^


def _archive_f32(values: List[Float32]) -> List[Float32]:
    var out = values.copy()
    if len(out) == 0:
        out.append(0.0)
    return out^


def host_archive_gbdt_text(text: String) raises -> HostArchiveGBDT:
    var saved = load_model_text(text)
    var integers = Dict[String, List[Int32]]()
    var floats = Dict[String, List[Float32]]()
    var metadata = Dict[String, Int]()
    var features = len(saved.fold_counts)
    var trees = saved.model.size()
    var non_symmetric = not saved.model.is_oblivious()
    var dim = 1
    if trees:
        dim = saved.model.non_symmetric_models[0].dim if non_symmetric else saved.model.weak_models[0].dim
    metadata["n_features"] = features
    metadata["n_trees"] = trees
    metadata["dim"] = dim
    var n_tables = len(saved.ctr_tables)
    var n_tensors = len(saved.tensor_ctr_registry.features)
    if n_tables and n_tensors:
        raise Error("a model that holds both one-feature and combined-feature categorical statistics (CTRs) cannot be applied")
    if saved.ctr_column_count != n_tables:
        raise Error("a model with " + String(saved.ctr_column_count) + " CTR columns and " + String(n_tables) + " CTR tables cannot score a new row")
    var n_input = features
    if n_tensors:
        n_input = saved.tensor_ctr_registry.first_model_column
        if n_input + n_tensors != features:
            raise Error("saved GBDT tensor CTR apply plan does not end at the last model column")
    elif n_tables:
        # the tree-CTR columns (feature combinations) are the model's last
        # columns and read the raw input through their maps: the column
        # plan of the simple CTRs covers the columns before them
        n_input = column_plan(
            saved.ctr_tables, features - len(saved.combination_ctrs.tables)
        ).n_input_features
    if not saved.combination_ctrs.is_empty():
        if n_tensors or not n_tables:
            raise Error("a saved GBDT model with feature combinations carries simple CTR tables and no tensor CTR registry")
        saved.combination_ctrs.check(n_input, features)
    metadata["n_input_features"] = n_input
    metadata["n_ctr_tables"] = n_tables
    metadata["n_tensor_tables"] = n_tensors
    var ctr_ints = List[Int]()
    var ctr_floats = List[Float32]()
    var tensor_ints = List[Int]()
    var tensor_floats = List[Float32]()
    var counts = List[Int]()
    for i in range(n_tables):
        ref table = saved.ctr_tables[i]
        if table.ctr_type != 0 and table.ctr_type != 4 and table.ctr_type != 5:
            raise Error("saved GBDT CTR table type " + ctr_type_name(table.ctr_type) + " has no prediction-time formula")
        ctr_ints.append(table.column)
        ctr_ints.append(table.source_feature)
        ctr_ints.append(table.ctr_type)
        ctr_ints.append(table.counter_denominator)
        ctr_ints.append(table.target_classes_count)
        ctr_ints.append(table.target_border_idx)
        ctr_ints.append(len(counts))
        ctr_ints.append(len(table.counts))
        ctr_floats.append(table.prior_num)
        ctr_floats.append(table.prior_denom)
        ctr_floats.append(table.shift)
        ctr_floats.append(table.scale)
        counts.extend(table.counts.copy())
    # THE COMBINATION SECTION (tree CTRs), the tail of the three CTR arrays
    # after the `n_ctr_tables` records; a model without combinations writes
    # no tail, so its arrays are what they were. `gbdt/gbdt_host_ctr.mojo::
    # _combination_section` reads it back.
    #   ctr_ints:   n_maps, n_combination_tables; per map: n_members, groups,
    #               (kind, feature, value, nan_side) per member, then the
    #               tuples (groups x n_members words); per table the eight
    #               `ctr_ints` fields of a CTR table (source = its map)
    #   ctr_floats: per map, one border per member; per table the four
    #               `ctr_floats` fields
    #   ctr_counts: the tables' counts, at the offsets their records name
    if not saved.combination_ctrs.is_empty():
        ctr_ints.append(len(saved.combination_ctrs.maps))
        ctr_ints.append(len(saved.combination_ctrs.tables))
        # driver-loop: over the model's combination maps and their members
        for i in range(len(saved.combination_ctrs.maps)):
            ref cmap = saved.combination_ctrs.maps[i]
            ctr_ints.append(len(cmap.members))
            ctr_ints.append(cmap.groups())
            for j in range(len(cmap.members)):
                ctr_ints.append(cmap.members[j].kind)
                ctr_ints.append(cmap.members[j].feature)
                ctr_ints.append(cmap.members[j].value)
                ctr_ints.append(cmap.members[j].nan_side)
                ctr_floats.append(cmap.members[j].border)
            # one pass over the map's tuple words (model data, not rows)
            for w in range(len(cmap.tuples)):
                if cmap.tuples[w] > UInt32(2147483647):
                    raise Error("a combination map holds a category code past int32")
                ctr_ints.append(Int(cmap.tuples[w]))
        # driver-loop: over the model's combination tables
        for i in range(len(saved.combination_ctrs.tables)):
            ref table = saved.combination_ctrs.tables[i]
            if table.ctr_type != 0 and table.ctr_type != 4 and table.ctr_type != 5:
                raise Error("saved GBDT combination table type " + ctr_type_name(table.ctr_type) + " has no prediction-time formula")
            ctr_ints.append(table.column)
            ctr_ints.append(table.source_feature)
            ctr_ints.append(table.ctr_type)
            ctr_ints.append(table.counter_denominator)
            ctr_ints.append(table.target_classes_count)
            ctr_ints.append(table.target_border_idx)
            ctr_ints.append(len(counts))
            ctr_ints.append(len(table.counts))
            ctr_floats.append(table.prior_num)
            ctr_floats.append(table.prior_denom)
            ctr_floats.append(table.shift)
            ctr_floats.append(table.scale)
            counts.extend(table.counts.copy())
    for i in range(n_tensors):
        ref table = saved.tensor_ctr_registry.features[i].table
        tensor_ints.append(len(table.source_features))
        tensor_ints.extend(table.source_features.copy())
        tensor_ints.extend(table.cardinalities.copy())
        tensor_ints.append(len(table.splits))
        for split in table.splits:
            tensor_ints.append(Int(split.feature_id))
            tensor_ints.append(Int(split.bin_idx))
            tensor_ints.append(Int(split.split_type))
        tensor_ints.append(table.target_classes_count)
        tensor_ints.append(table.target_border_idx)
        tensor_ints.append(table.denominator)
        tensor_ints.append(len(counts))
        tensor_ints.append(len(table.counts))
        tensor_floats.append(table.prior_num)
        tensor_floats.append(table.prior_denom)
        counts.extend(table.counts.copy())
    metadata["n_ctr_ints"] = len(ctr_ints)
    metadata["n_ctr_floats"] = len(ctr_floats)
    metadata["n_tensor_ints"] = len(tensor_ints)
    metadata["n_tensor_floats"] = len(tensor_floats)
    metadata["n_ctr_counts"] = len(counts)
    integers["ctr_ints"] = _archive_i32(ctr_ints)
    integers["tensor_ints"] = _archive_i32(tensor_ints)
    integers["ctr_counts"] = _archive_i32(counts)
    floats["ctr_floats"] = _archive_f32(ctr_floats)
    floats["tensor_floats"] = _archive_f32(tensor_floats)
    var flags = List[Int]()
    var borders = List[Float32]()
    var border_offsets = List[Int](length=1, fill=0)
    for i in range(features):
        flags.append(Int(saved.one_hot[i]) if len(saved.one_hot) else 0)
        borders.extend(saved.borders[i].copy())
        border_offsets.append(len(borders))
    metadata["n_borders"] = len(borders)
    integers["fold_counts"] = _archive_i32(saved.fold_counts)
    integers["one_hot"] = _archive_i32(flags)
    integers["nan_treatment"] = _archive_i32(saved.nan_treatment)
    integers["border_offsets"] = _archive_i32(border_offsets)
    floats["borders"] = _archive_f32(borders)
    var tree_offsets = List[Int](length=1, fill=0)
    var leaf_offsets = List[Int](length=1, fill=0)
    var split_feature = List[Int]()
    var split_bin = List[Int]()
    var split_take_bin = List[Int]()
    var set_tail = List[UInt32]()
    var node_left = List[Int]()
    var node_right = List[Int]()
    var leaves = List[Float32]()
    for i in range(trees):
        if non_symmetric:
            ref tree = saved.model.non_symmetric_models[i]
            if tree.dim != dim:
                raise Error("saved GBDT trees disagree on output dimension")
            for j in range(len(tree.model_structure.nodes)):
                ref node = tree.model_structure.nodes[j]
                split_feature.append(Int(node.feature_id))
                split_bin.append(Int(node.bin))
                # The model enum is TakeBin=0/TakeGreater=1; the CPU apply
                # buffer is a Boolean flag (TakeBin=1/TakeGreater=0).
                if Int(tree.model_structure.split_types[j]) == BIN_SPLIT_TAKE_SET:
                    # (lane w1070) a category-set node: flag 2, and its bin
                    # becomes the place of its eight set words, which go
                    # after the last tree's records (`host_set_tail_close`)
                    var first = Int(node.bin) * SET_SPLIT_WORDS
                    if first + SET_SPLIT_WORDS > len(tree.model_structure.set_words):
                        raise Error("saved GBDT tree " + String(i) + " node " + String(j) + " names a category set "
                            + "the tree does not hold")
                    split_bin[len(split_bin) - 1] = len(set_tail)
                    split_take_bin.append(HOST_TAKE_SET)
                    for w in range(SET_SPLIT_WORDS):  # small-loop(the eight words of one set)
                        set_tail.append(tree.model_structure.set_words[first + w])
                else:
                    split_take_bin.append(1 if Int(tree.model_structure.split_types[j]) == BIN_SPLIT_TAKE_BIN else 0)
                node_left.append(Int(node.left_subtree))
                node_right.append(Int(node.right_subtree))
            leaves.extend(tree.leaf_values.copy())
        else:
            ref tree = saved.model.weak_models[i]
            if tree.dim != dim:
                raise Error("saved GBDT trees disagree on output dimension")
            for split in tree.structure.splits:
                split_feature.append(Int(split.feature_id))
                split_bin.append(Int(split.bin_idx))
                split_take_bin.append(1 if Int(split.split_type) == BIN_SPLIT_TAKE_BIN else 0)
                node_left.append(0)
                node_right.append(0)
            leaves.extend(tree.leaf_values.copy())
        tree_offsets.append(len(split_feature))
        leaf_offsets.append(len(leaves))
    metadata["n_splits"] = len(split_feature)
    metadata["n_leaf_values"] = len(leaves)
    integers["tree_offsets"] = _archive_i32(tree_offsets)
    integers["leaf_offsets"] = _archive_i32(leaf_offsets)
    integers["split_feature"] = _archive_i32(split_feature)
    # (lane w1070) the set words of the category-set nodes after the last record; nothing for a model without one
    var split_bin_words = _archive_i32(split_bin)
    var split_take_words = _archive_i32(split_take_bin)
    host_set_tail_close(split_bin_words, split_take_words, set_tail, len(split_feature))
    integers["split_bin"] = split_bin_words^
    integers["split_take_bin"] = split_take_words^
    integers["node_left"] = _archive_i32(node_left)
    integers["node_right"] = _archive_i32(node_right)
    floats["leaves"] = _archive_f32(leaves)
    return HostArchiveGBDT(integers^, floats^, metadata^, saved.model.bias, saved.model.bias_rest.copy(), non_symmetric)
