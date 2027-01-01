# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FOREST MADE BY NAME FROM ITS ARRAYS (2026-12-17, one name per feature: was HostForest, lane misc-a 2026-12-07):
the named constructors RandomForestClassifier.from_arrays, RandomForestRegressor.from_arrays,
ExtraTreesClassifier.from_arrays and ExtraTreesRegressor.from_arrays (core/schema/forest.json, extra_trees.json:
*, offsets, colid, quesval, left_child, leaves, n_features, n_trees, num_outputs, classes (the classifiers),
inference_engine='sequential', missing_go_to_left=None, n_node_samples=None, device=None). The old door's checks (bindings/
host_tree_native_door.mojo `host_tree_initialize_forest` :213-275) in their order and words, then THE ONE TAIL of every
model file's load (core/archive_load_state.mojo `archive_load_state`): the class the name constructs, made by name ON
THE DEVICE `device` NAMES, the five model arrays and the scalars imported as `archive_load_forest` imports a saved
forest file's (xtrees/archive_member_trees.mojo, the same blocks), the classes restored. The state is an ordinary
fitted RandomForest* / ExtraTrees* state: its predict, predict_proba, TreeExplainer covers and every attribute answer
as for a fitted or loaded model of that class, on the CPU or a GPU. HostForest ran on the CPU whatever its `device`
said (the device was recorded, not obeyed); that is gone with it. HostForest.from_file is load_model of the same file.

The C library's construction by name reaches `host_forest_new_named` through core/member_host_params.mojo
`member_host_named_state` (core/host_forest_words.mojo `host_forest_serves`: one family compare, then the name's
suffix). SECOND BINARY: the C library only (it imports the archive load tail); no state of its own. Cost: once per
construction, one copy of each array into its block (the import copies it once more, as a loaded file's blocks are);
nothing per row."""
from std.math import inf
from ensemble.forest_member_flags import FM_BLOCK_MISSING_LEFT, FM_BLOCK_NODE_COUNTS
from ensemble.missing_side import MISSING_ALL_LEFT
from core.member_host_make import MemberNamed
from core.member_schema import schema_check_on
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_STAGE_CONSTRUCT,
)
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_HOST_FOREST_NEW
from core.abi.abi_core import MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY
from core.member_dtypes import MEMBER_I32, MEMBER_U8
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block_f64, archive_block_f32, archive_value_text,
    ARCHIVE_DEVICE_GPU, ARCHIVE_DEVICE_CPU, ARCHIVE_DEVICE_DEFAULT,
)
from core.archive_load_state import archive_load_state  # the one load tail (lane w55-layers: its own module)

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]

from core.host_forest_words import FOREST_FROM_ARRAYS
def _value(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], name: String) -> SchemaValue:
    """The given value of `name`, else its schema default."""
    for k in range(len(keys)):  # small-loop(the given values)
        if keys[k] == name:
            return values[k].copy()
    for j in range(len(e.params)):  # small-loop(the class's parameters)
        if e.params[j].name == name:
            return e.params[j].default_value.copy()
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _numbers(var v: SchemaValue) -> List[Float64]:
    """An array or a tuple of numbers as its float64 words, taken out of `v` by swap (audit-misc: `_value` already
    copied the value; this was a second copy of every model array); anything else: none."""
    var out = List[Float64]()
    if v.kind == SCHEMA_VALUE_ARRAY or v.kind == SCHEMA_VALUE_NUMBERS:
        swap(out, v.numbers)
    return out^


def _is_array(v: SchemaValue) -> Bool:
    return v.kind == SCHEMA_VALUE_ARRAY or v.kind == SCHEMA_VALUE_NUMBERS


def _block_i32(block: Int, words: List[Float64], rows: Int, cols: Int) -> ArchiveBlock:
    """An int32 block of the given words (each a whole number: the door's `host_tree_array` '<i4' admission)."""
    var bytes = List[UInt8](length=max(4 * len(words), 4), fill=UInt8(0))
    var dst = _I32P(unsafe_from_address=Int(bytes.unsafe_ptr()))
    for i in range(len(words)):  # driver-loop: over the array's words (once per construction: the block's copy)
        dst[unsafe_offset=i] = Int32(Int(words[i]))
    return ArchiveBlock(block, rows, cols, MEMBER_I32, bytes^)


def _positive_int(v: SchemaValue) -> Int:
    """An exact int of at least 1, else 0 (the door's `type(...) is int and >= 1`)."""
    if v.kind == SCHEMA_VALUE_INT and v.integer >= 1:
        return Int(v.integer)
    return 0


def _device_word(v: SchemaValue) raises -> Int:
    """The construction's `device` as the load tail's ARCHIVE_DEVICE_* word (None: the library's own). The construct
    stage already refused another value in the device parameter's words."""
    if v.kind == SCHEMA_VALUE_NONE:
        return ARCHIVE_DEVICE_DEFAULT
    if v.kind == SCHEMA_VALUE_TEXT and v.text == "cpu":
        return ARCHIVE_DEVICE_CPU
    if v.kind == SCHEMA_VALUE_TEXT and v.text == "gpu":
        return ARCHIVE_DEVICE_GPU
    raise Error("ValueError: device must be 'gpu', 'cpu' or None")


def host_forest_new_named(index: Int, e: SchemaEstimator, keys: List[String],
                          values: List[SchemaValue]) raises -> MemberNamed:
    """<Class>.from_arrays by name (module note): the old door's checks in its order and words, then the load tail on
    the device `device` names. Once per construction."""
    schema_check_on(e, keys, values, SCHEMA_STAGE_CONSTRUCT, True)
    var name = String("")
    var forests: List[String] = ["RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier",
                                 "ExtraTreesRegressor"]
    for i in range(4):  # small-loop(the four forest classes)
        if e.name == forests[i] + String(FOREST_FROM_ARRAYS):
            name = forests[i].copy()
    var engine = _value(e, keys, values, "inference_engine")
    if not (name == "RandomForestClassifier" or name == "RandomForestRegressor" or name == "ExtraTreesClassifier"
            or name == "ExtraTreesRegressor"):
        raise Error("not a forest estimator this loader reads")
    if engine.kind != SCHEMA_VALUE_TEXT or (engine.text != "sequential" and engine.text != "parallel_groves"):
        raise Error("inference_engine must be sequential or parallel_groves")
    var device = _device_word(_value(e, keys, values, "device"))
    var classifier = name.endswith("Classifier")
    var extra = name.startswith("ExtraTrees")
    var array_names: List[String] = ["offsets", "colid", "quesval", "left_child", "leaves"]
    var arrays = List[List[Float64]]()
    for i in range(5):  # small-loop(the five model arrays)
        var v = _value(e, keys, values, array_names[i])
        if not _is_array(v):
            raise Error("TypeError: " + array_names[i] + " must be a native buffer array")
        arrays.append(_numbers(v^))
    var features = _positive_int(_value(e, keys, values, "n_features"))
    var trees = _positive_int(_value(e, keys, values, "n_trees"))
    var outputs = _positive_int(_value(e, keys, values, "num_outputs"))
    if features == 0 or trees == 0 or outputs == 0:
        raise Error("forest features, trees and outputs must be positive ints")
    var nodes = len(arrays[1])
    if (len(arrays[0]) != trees + 1 or nodes < trees or len(arrays[2]) != nodes or len(arrays[3]) != nodes
            or len(arrays[4]) // outputs != nodes or len(arrays[4]) % outputs != 0):
        raise Error("forest model array shapes do not match metadata")
    if Int(arrays[0][0]) != 0 or Int(arrays[0][trees]) != nodes:
        raise Error("forest model array shapes do not match metadata")
    var load = ArchiveLoad(name.copy())
    load.put(String("inference_engine"), archive_value_text(engine.text))
    var classes = _value(e, keys, values, "classes")
    var labels = List[Float64]()
    if classifier:
        if classes.kind == SCHEMA_VALUE_NONE:
            raise Error("a classifier archive must carry num_outputs classes")
        if not _is_array(classes):
            raise Error("TypeError: class labels require a native sequence or array")
        if classes.kind == SCHEMA_VALUE_ARRAY and classes.cols > 0:
            raise Error("forest class labels must be a native vector")
        labels = _numbers(classes^)
        if len(labels) != outputs:
            raise Error("a classifier archive must carry num_outputs classes")
    elif outputs != 1:
        raise Error("a regressor archive must carry one output")
    # (lane w1101) scikit-learn stores inf as the threshold of a node that sends every number left and the missing
    # values right; this layout stores the largest float32 there (ensemble/missing_side.mojo MISSING_ALL_LEFT)
    for i in range(nodes):  # driver-loop: over the given thresholds (once per construction)
        if arrays[2][i] == inf[DType.float64]():
            arrays[2][i] = Float64(MISSING_ALL_LEFT)
    # the blocks, as `archive_load_forest` imports a saved file's (core/archive_member_trees.mojo)
    load.block(_block_i32(MEMBER_BLOCK_FAMILY, arrays[0], 1, len(arrays[0])))
    load.block(_block_i32(MEMBER_BLOCK_FAMILY + 1, arrays[1], 1, nodes))
    load.block(archive_block_f32(MEMBER_BLOCK_FAMILY + 2, arrays[2], 1, nodes))
    load.block(_block_i32(MEMBER_BLOCK_FAMILY + 3, arrays[3], 1, nodes))
    load.block(archive_block_f32(MEMBER_BLOCK_FAMILY + 4, arrays[4], nodes, outputs))
    # THE NODE COUNTS (optional `n_node_samples`; ensemble/forest_member_flags.mojo FM_BLOCK_NODE_COUNTS): each node's
    # training sample count or summed sample weight (scikit-learn's tree_.weighted_n_node_samples, as whole numbers),
    # imported as a model file's `n_node_samples` member is (xtrees/archive_member_trees.mojo `_load_fitted_rest`:
    # before the scalars block, which completes the import), so TreeExplainer made without background data reads them
    # as its covers. Not given (the default): the state holds none, as before. One compare for a construction without
    # them; with them one pass over the nodes, once per construction.
    var given_counts = _value(e, keys, values, "n_node_samples")
    if given_counts.kind != SCHEMA_VALUE_NONE:
        if not _is_array(given_counts):
            raise Error("TypeError: n_node_samples must be a native buffer array")
        var node_counts = _numbers(given_counts^)
        if len(node_counts) != nodes:
            raise Error("ValueError: n_node_samples must hold one value per node (" + String(nodes) + "), got "
                + String(len(node_counts)))
        for i in range(nodes):  # driver-loop: over the given node counts (once per construction)
            var c = node_counts[i]
            if not (c >= 0.0 and c <= 2147483647.0) or c != Float64(Int(c)):
                raise Error("ValueError: n_node_samples must hold whole numbers from 0 to 2147483647 (each node's "
                    + "training sample count or summed sample weight)")
        # A SPLIT NODE HOLDS ITS TWO CHILDREN'S SUM (the samples that reach a node go to one child or the other). The
        # explainer reads a cover only as a child's share of its parent and a leaf's share of the root; with a parent
        # that is not its children's sum the values would no longer add up to the prediction, without a word. Refused
        # here in words. A node whose left child is not a node of its tree is left to the model arrays' own checks.
        # One more pass over the nodes, once per construction with counts.
        for t in range(trees):  # driver-loop: over the trees
            var first_f = arrays[0][t]
            var end_f = arrays[0][t + 1]
            if not (first_f >= 0.0 and end_f >= first_f and end_f <= Float64(nodes)):
                continue
            var first = Int(first_f)
            var span = Int(end_f) - first
            for i in range(first, first + span):  # driver-loop: over one tree's nodes
                var left_f = arrays[3][i]
                if not (left_f >= 1.0 and left_f < Float64(span - 1)):
                    continue
                var child = first + Int(left_f)
                if node_counts[i] != node_counts[child] + node_counts[child + 1]:
                    raise Error("ValueError: n_node_samples: node " + String(i) + " holds " + String(Int(node_counts[i]))
                        + " but its two children hold " + String(Int(node_counts[child])) + " and "
                        + String(Int(node_counts[child + 1])) + "; a split node's value must be the sum of its two "
                        + "children's")
        load.block(_block_i32(FM_BLOCK_NODE_COUNTS, node_counts, 1, nodes))
    # (lane w1101) THE MISSING SIDES (optional `missing_go_to_left`, scikit-learn's tree_ array): one word a node, 1 when
    # a missing value goes left, imported as a model file's member of that name is. Not given: the completing import
    # makes them from the node counts when those are given (the child with more training samples)
    var given_sides = _value(e, keys, values, "missing_go_to_left")
    if given_sides.kind != SCHEMA_VALUE_NONE:
        if not _is_array(given_sides):
            raise Error("TypeError: missing_go_to_left must be a native buffer array")
        var sides = _numbers(given_sides^)
        if len(sides) != nodes:
            raise Error("ValueError: missing_go_to_left must hold one value per node (" + String(nodes) + "), got "
                + String(len(sides)))
        var bytes = List[UInt8](length=nodes, fill=UInt8(0))
        for i in range(nodes):  # driver-loop: over the given sides (once per construction)
            if sides[i] != 0.0 and sides[i] != 1.0:
                raise Error("ValueError: missing_go_to_left must hold 0 (right) or 1 (left) for each node")
            if sides[i] == 1.0 and arrays[3][i] >= 0.0:
                bytes[i] = UInt8(1)
        load.block(ArchiveBlock(FM_BLOCK_MISSING_LEFT, 1, nodes, MEMBER_U8, bytes^))
    var scalars: List[Float64] = [Float64(features), Float64(trees), Float64(nodes), Float64(outputs),
                                  Float64(outputs) if classifier else 0.0]
    if extra:
        # the metadata words an ExtraTrees state carries (meta 2 .. 4 its fitted depth cap, max depth and max
        # features: the arrays constructor gives none, so they are 0, as a file without them would load)
        scalars.append(6.0)
        for _ in range(6):  # small-loop(the six metadata words)
            scalars.append(0.0)
    else:
        scalars.append(0.0)
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    if classifier:
        load.classes = outputs
        var whole = True
        for c in range(len(labels)):  # small-loop(the classes)
            var v = labels[c]
            whole = whole and v == v and v > -9.0e15 and v < 9.0e15 and v == Float64(Int(v))
        if whole:
            var words = List[Int](capacity=len(labels))
            for c in range(len(labels)):  # small-loop(the classes)
                words.append(Int(labels[c]))
            load.labels_i64(words)
        else:
            load.labels_f64(labels)
    load.not_held(String("feature_importances_"))
    load.not_held(String("oob_score_"))
    load.not_held(String("oob_decision_function_") if classifier else String("oob_prediction_"))
    load.fitted_shape(features, 1, outputs if classifier else 0)
    # the class the name constructs, on the device `device` names (HostForest forced the CPU and kept its device as a
    # recorded word: a device recorded and not obeyed; deleted 2026-12-17)

    return archive_load_state(load^, device)



def host_forest_admit_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The trees unit's answer to SEAM_HOST_FOREST_NEW (core/seam_host_forest.mojo's split form, lane split-seams-b;
    core/seam_ids_b.mojo's layout): True when `seam` is it. Once per construction."""
    if seam == SEAM_HOST_FOREST_NEW:
        var e = MutPointer[SchemaEstimator, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var keys = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        var values = MutPointer[List[SchemaValue], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))
        MutPointer[MemberNamed, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 3))[] = host_forest_new_named(
            seam_word(pp, np, 1), e[], keys[], values[])
        return True
    return False
