# SPDX-License-Identifier: Apache-2.0
"""HostForest MADE BY NAME FROM ITS ARRAYS (lane misc-a, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1 'FOREST /
GBDT import constructors', section 6 decision (k)): bindings/mojolearn/_forest_host.py HostForest(*, estimator,
offsets, colid, quesval, left_child, leaves, n_features, n_trees, num_outputs, classes=None, device=None,
inference_engine='sequential'), the checks of its door (bindings/host_tree_native_door.mojo
`host_tree_initialize_forest` :213-275) in their order and words, then THE ONE TAIL of every model file's load
(core/archive_member_common.mojo `archive_load_state`): the saved class (`estimator`: RandomForestClassifier /
-Regressor, ExtraTreesClassifier / -Regressor) made by name, the five model arrays and the scalars imported as
`archive_load_forest` imports a saved forest file's (core/archive_member_trees.mojo, the same blocks), the classes
restored. Decision (k): a saved forest reaches the core as its RandomForest* / ExtraTrees* state; the C state of a
HostForest is that state (its predict, predict_proba and n_features_in_ the forest member's predict route over the
imported arrays, the route Python's HostForest takes: core/forest_member_run.mojo kinds 2 / 3 note).

`HostForest.from_file(path)` is mojolearn_model_load over the file's bytes (the C form of a path is the language's).

The C library's construction by name reaches `host_forest_new_named` through core/member_host_params.mojo
`member_host_named_state` (one name compare: RESULT WIRING W-HOST-1). SECOND BINARY: the C library only (it
imports the archive load tail); no state of its own. Cost: once per construction, one copy of each array into its
block (the import copies it once more, as a loaded file's blocks are); nothing per row."""
from core.member_host_door import MemberNamed
from core.member_families import MEMBER_FAMILY_EXTRA_TREES
from core.member_schema import schema_check_on
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_STAGE_CONSTRUCT,
)
from core.member_abi import MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_I32
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block_f64, archive_block_f32, archive_load_state, archive_value_text,
    ARCHIVE_DEVICE_GPU, ARCHIVE_DEVICE_CPU, ARCHIVE_DEVICE_DEFAULT,
)

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def host_forest_serves(e: SchemaEstimator) -> Bool:
    """The construction this file makes: HostForest (core/schema/trees_extra.json: ExtraTrees family 15, kind 2).
    Lane audit-wire: two integer compares per construction by name; the name is compared only for that family and kind
    (was a string compare at EVERY construction by name)."""
    return e.family == MEMBER_FAMILY_EXTRA_TREES and e.kind == 2 and e.name == "HostForest"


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
        dst[i] = Int32(Int(words[i]))
    return ArchiveBlock(block, rows, cols, MEMBER_I32, bytes^)


def _positive_int(v: SchemaValue) -> Int:
    """An exact int of at least 1, else 0 (the door's `type(...) is int and >= 1`)."""
    if v.kind == SCHEMA_VALUE_INT and v.integer >= 1:
        return Int(v.integer)
    return 0


def host_forest_new_named(index: Int, e: SchemaEstimator, keys: List[String],
                          values: List[SchemaValue]) raises -> MemberNamed:
    """HostForest by name (module note): the door's checks in its order and words, then the load tail. Once per
    construction."""
    schema_check_on(e, keys, values, SCHEMA_STAGE_CONSTRUCT, True)
    var estimator = _value(e, keys, values, "estimator")
    var engine = _value(e, keys, values, "inference_engine")
    var name = estimator.text if estimator.kind == SCHEMA_VALUE_TEXT else String("")
    if not (name == "RandomForestClassifier" or name == "RandomForestRegressor" or name == "ExtraTreesClassifier"
            or name == "ExtraTreesRegressor"):
        raise Error("not a forest estimator this loader reads")
    if engine.kind != SCHEMA_VALUE_TEXT or (engine.text != "sequential" and engine.text != "parallel_groves"):
        raise Error("inference_engine must be sequential or parallel_groves")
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
    # the blocks, as `archive_load_forest` imports a saved file's (core/archive_member_trees.mojo)
    load.block(_block_i32(MEMBER_BLOCK_FAMILY, arrays[0], 1, len(arrays[0])))
    load.block(_block_i32(MEMBER_BLOCK_FAMILY + 1, arrays[1], 1, nodes))
    load.block(archive_block_f32(MEMBER_BLOCK_FAMILY + 2, arrays[2], 1, nodes))
    load.block(_block_i32(MEMBER_BLOCK_FAMILY + 3, arrays[3], 1, nodes))
    load.block(archive_block_f32(MEMBER_BLOCK_FAMILY + 4, arrays[4], nodes, outputs))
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
    # HostForest predicts on the CPU (its class doc: "a saved random forest or extra-trees model that predicts on the
    # CPU"); its `device` is the device the file recorded, kept as given and not a route (the door stores it)
    return archive_load_state(load^, ARCHIVE_DEVICE_CPU)
