# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HostForest MADE BY NAME FROM ITS ARRAYS (lane misc-a, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1 'FOREST /
GBDT import constructors', section 6 decision (k)): bindings/mojolearn/_forest_host.py HostForest(*, estimator,
offsets, colid, quesval, left_child, leaves, n_features, n_trees, num_outputs, classes=None, device=None,
inference_engine='sequential', n_node_samples=None: the optional node counts, THE NODE COUNTS in
`host_forest_new_named`), the checks of its door (bindings/host_tree_native_door.mojo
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
from std.os.path import exists
from ensemble.forest_member_run import FM_FLAG_HOST_SAVED
from ensemble.forest_member_flags import FM_BLOCK_NODE_COUNTS
from core.member_host_door import MemberNamed
from core.member_families import MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_GBDT
from core.member_schema import schema_check_on
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_STAGE_CONSTRUCT,
)
from core.member_schema_text import schema_repr_text
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_HOST_FOREST_NEW
from core.member_abi import MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_FEATURE_IMPORTANCES, MEMBER_I32
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block_f64, archive_block_f32, archive_value_text,
    archive_value_int, archive_value_float, archive_value_none, archive_members_of, archive_saved_text,
    archive_c_refusal, archive_block_of, ARCHIVE_DEVICE_GPU, ARCHIVE_DEVICE_CPU, ARCHIVE_DEVICE_DEFAULT,
    archive_load_class_codes,
)
from core.archive_load_state import archive_load_state  # the one load tail (lane w55-layers: its own module)
from xtrees.archive_member_trees import archive_load_forest
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    NativeArchivePlan, native_archive_forest_plan, native_archive_forest_device, native_archive_text_check,
    native_archive_gbdt_plan, archive_utf8_text, archive_i64, archive_f64,
    ARCHIVE_GBDT_MODEL, ARCHIVE_GBDT_META, ARCHIVE_GBDT_BIAS, ARCHIVE_GBDT_CATEGORY_MAP, ARCHIVE_GBDT_IMPORTANCES,
    ARCHIVE_MODE_FAST, ARCHIVE_MODE_IDENTICAL,
)
from gbdt.native_archive_gbdt_text import native_archive_gbdt_text_plan  # lane split-seams-b (moved unchanged)

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


# `host_forest_serves`: core/host_forest_words.mojo (lane split-seams-b, moved unchanged: the shared construction asks
# it without compiling this loader), imported back
from core.host_forest_words import host_forest_serves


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
    construction. The two named constructors over a saved file (`host_forest_serves`) go to their loaders."""
    if e.name == "HostForest.from_file":
        return host_forest_from_file(e, keys, values)
    if e.name == "HostGBDT.from_file":
        return host_gbdt_from_file(e, keys, values)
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
    load.done_flags = FM_FLAG_HOST_SAVED  # parity-main G14: HostForest's refusal words (forest member note)
    return archive_load_state(load^, ARCHIVE_DEVICE_CPU)


# ---- the saved-model files' named constructors (lane parity-classic2, 2026-12-07) ----
#
# `HostForest.from_file(path)` and `HostGBDT.from_file(path)` (bindings/mojolearn/_forest_host.py:150,
# bindings/mojolearn/_gbdt_host.py:114; the door's bindings/host_archive_native_door.mojo `host_archive_forest` :2029
# and `host_archive_gbdt` :2145) as the schema's named constructors "HostForest.from_file" / "HostGBDT.from_file"
# (C56: every adapter offers them from the manifest; nothing in a runtime). The core reads the file at `path` (as
# BpeTokenizer.from_files reads its two), then the OLD HostForest / HostGBDT loader's checks in their order and words
# (the readers core/native_archive_reader.mojo `native_archive_forest_plan` / `native_archive_gbdt_plan` /
# `native_archive_gbdt_text_plan`, the path's place in a refusal taken by "mojolearn: the model bytes"), then THE ONE
# LOAD TAIL (core/archive_member_common.mojo `archive_load_state`). Decision (k): a HostForest's C state is the saved
# RandomForest* / ExtraTrees* state; a HostGBDT's is a HostGBDT state (GBDT kind 6) made by name from the file's
# fields, so every HostGBDT read (n_trees, model_, model_sha256, approx_dim_, n_classes_) answers it as it answers a
# HostGBDT made from its text, and the file's feature importances are set on it after (ArchiveLoad.after; the member
# keeps its model: gbdt/gbdt_member.mojo `_import`). Cost: once per load: one read of the file, one decode of its
# members, the loader's checks; a HostGBDT's text is parsed twice (the loader's cross-checks, then the construction's
# hook, which the old door did once: a load-time cost only, nothing per call or per row).


def _path_of(e: SchemaEstimator, keys: List[String], values: List[SchemaValue]) raises -> String:
    """The construction's `path` (its kind refused by the construct stage in Python's `open` words)."""
    schema_check_on(e, keys, values, SCHEMA_STAGE_CONSTRUCT, True)
    var path = _value(e, keys, values, "path")
    if path.kind != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: expected str, bytes or os.PathLike object, not NoneType")
    return path.text.copy()


def _file_bytes(path: String) raises -> List[UInt8]:
    """The whole file at `path` (Python's `open(path, 'rb').read()` of the old loader's reader)."""
    # parity-main G14: a missing file is refused in Python's open() words, as origin/main's loader opened it with
    # Python's open (bindings/classical_archive_read_door.mojo:304); one stat per load
    if not exists(path):
        raise Error("FileNotFoundError: [Errno 2] No such file or directory: " + schema_repr_text(path))
    var data = List[UInt8]()
    try:
        with open(path, "r") as f:
            data = f.read_bytes()
    except error:
        raise Error("OSError: mojolearn: cannot read the model file " + schema_repr_text(path) + ": " + String(error))
    return data^


def host_forest_from_file(e: SchemaEstimator, keys: List[String], values: List[SchemaValue]) raises -> MemberNamed:
    """HostForest.from_file(path): the saving class looked up first (the door's `_ESTIMATORS[estimator]`: a class it
    does not read raises Python's KeyError), the old HostForest reader's checks (`native_archive_forest_plan`: the
    groves file's identical mode, meta, the five arrays' agreement, the classes; then the device member's refusal),
    then the forest file's load (`archive_load_forest`: the state of the saving class on the CPU, as
    `host_forest_new_named` makes it). Once per load."""
    var path = _path_of(e, keys, values)
    var bytes = _file_bytes(path)
    var members = archive_members_of(Int(bytes.unsafe_ptr()), len(bytes))
    var saved = archive_saved_text(members, String("estimator"))
    var classifier = saved == "RandomForestClassifier" or saved == "ExtraTreesClassifier"
    if not (classifier or saved == "RandomForestRegressor" or saved == "ExtraTreesRegressor"):
        raise Error("KeyError: " + schema_repr_text(saved))
    var tag = archive_saved_text(members, String("format"))
    var family_tag = String("mojolearn-extratrees-1") if saved.startswith("ExtraTrees") else String(
        "mojolearn-randomforest-1")
    var groves = tag == family_tag + "-parallel-groves-1"
    if tag != family_tag and not groves:
        raise Error("ValueError: mojolearn: the model bytes were saved by " + saved + ", which " + tag
            + " does not hold")
    try:
        var plan = native_archive_forest_plan(members, False, 0, groves, classifier)
        native_archive_forest_device(members, plan, False, 0)
    except error:
        raise Error(archive_c_refusal(String(error), members, List[List[String]]()))
    var load = archive_load_forest(members, tag)
    # lane audit-roundtrip: a forest file of a fit on class codes (marked `class_codes`) keeps the loaded state on codes,
    # as core/archive_member_entry.mojo `_made_of` does (this loader bypasses it): its class table was read as labels.
    # One scan of the member names per load
    archive_load_class_codes(load, members, saved)
    load.done_flags = FM_FLAG_HOST_SAVED  # parity-main G14: HostForest's refusal words (forest member note)
    var made = archive_load_state(load^, ARCHIVE_DEVICE_CPU)
    _ = members  # the import blocks borrow the decoded members' words: kept alive past the load
    _ = len(bytes)  # the decoded members view the file's bytes: kept alive past the load
    return made^


def host_gbdt_from_file(e: SchemaEstimator, keys: List[String], values: List[SchemaValue]) raises -> MemberNamed:
    """HostGBDT.from_file(path): the loss's refusals, the saving class looked up (the door's
    `GBDT_ESTIMATORS[estimator]`: KeyError for a class it does not read; OrderedRMSE and ExperimentalTwoLevelFeatureFreq
    save RMSE only), the old HostGBDT reader (`native_archive_gbdt_plan`, then `native_archive_gbdt_text_plan`: the
    parse and its meta / bias agreements, the saved numeric_mode, the category map and importances), then a HostGBDT
    made by name from the file's fields (estimator, loss, text, n_features_in, approx_dim, n_classes, numeric_mode,
    bias, category_map: the door's PACK), its importances set after. Once per load."""
    var path = _path_of(e, keys, values)
    var bytes = _file_bytes(path)
    var members = archive_members_of(Int(bytes.unsafe_ptr()), len(bytes))
    var tables = List[List[String]]()
    try:
        native_archive_text_check(members, String("loss"), False, 0)
    except error:
        raise Error(archive_c_refusal(String(error), members, tables))
    var saved = archive_saved_text(members, String("estimator"))
    var any_loss = saved == "GradientBoosting"
    if not (any_loss or saved == "OrderedRMSE" or saved == "ExperimentalTwoLevelFeatureFreq"):
        raise Error("KeyError: " + schema_repr_text(saved))
    var losses = List[String]()
    if not any_loss:
        losses.append(String("RMSE"))
    var plan = NativeArchivePlan()
    var text = String("")
    try:
        plan = native_archive_gbdt_plan(members, False, 0, saved, losses, any_loss)
        text = archive_utf8_text(members[plan.blocks[ARCHIVE_GBDT_MODEL]])
        _ = native_archive_gbdt_text_plan(members, plan, False, 0, String(""), True, String(""))
    except error:
        raise Error(archive_c_refusal(String(error), members, tables))
    ref meta = members[plan.blocks[ARCHIVE_GBDT_META]]
    var load = ArchiveLoad(String("HostGBDT"))
    load.put(String("estimator"), archive_value_text(saved))
    load.put(String("loss"), archive_value_text(plan.texts[0]))
    load.put(String("text"), archive_value_text(text))
    load.put(String("n_features_in"), archive_value_int(archive_i64(meta, 0)))
    load.put(String("approx_dim"), archive_value_int(archive_i64(meta, 1)))
    var classes = plan.ints[0]
    load.put(String("n_classes"), archive_value_none() if classes < 0 else archive_value_int(classes))
    # the file's numeric_mode as the door keeps it (its text, or None); a HostGBDT predicts on the CPU engine either
    # way, so the load is made in the library's own mode (MEMBER_ROUTE_MODE_DEFAULT: no mode refusal, as the door
    # refused none, and the shared tail adds no second numeric_mode: a file without one loads with None, as the door)
    if (plan.flags & ARCHIVE_MODE_FAST) != 0:
        load.put(String("numeric_mode"), archive_value_text(String("fast")))
    elif (plan.flags & ARCHIVE_MODE_IDENTICAL) != 0:
        load.put(String("numeric_mode"), archive_value_text(String("identical")))
    load.mode = -1  # core/member_route_rule.mojo MEMBER_ROUTE_MODE_DEFAULT
    load.put(String("bias"), archive_value_float(archive_f64(members[plan.blocks[ARCHIVE_GBDT_BIAS]], 0)))
    var category = plan.blocks[ARCHIVE_GBDT_CATEGORY_MAP]
    if category >= 0:
        # the map's exact int64 words (an INTEGERS value: core/gbdt_schema.mojo `_category_map_words` reads `exact`)
        ref words = members[category]
        var value = SchemaValue(SCHEMA_VALUE_ARRAY, 0.0, String(""))
        for k in range(words.layout.count):  # small-loop(the category map's words, once per load)
            var word = archive_i64(words, k)
            value.exact.append(Int64(word))
            value.numbers.append(Float64(word))
        load.put(String("category_map"), value^)
    var importances = plan.blocks[ARCHIVE_GBDT_IMPORTANCES]
    if importances >= 0:
        ref imp = members[importances]
        load.after.append(archive_block_of(MEMBER_BLOCK_FEATURE_IMPORTANCES, imp, 1, imp.layout.count))
    # HostGBDT takes no device (CPU inference only: its schema's devices); the library's own route
    var made = archive_load_state(load^, ARCHIVE_DEVICE_DEFAULT)
    _ = members  # the importances block borrows the decoded member's words: kept alive past the load
    _ = len(bytes)
    return made^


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
