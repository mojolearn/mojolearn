# SPDX-License-Identifier: Apache-2.0
"""THE MODEL FILES OF THE TREE MEMBERS (lane P3-S1 SAVE-LOAD; docs/plans/C_LIBRARY_PASS3_SPEC.md section 6): per
format, SAVE (a fitted C state -> the ONE writer Python's save calls, core/native_archive_writer.mojo) and LOAD (the
ONE reader Python's load calls, core/native_archive_reader.mojo -> core/archive_member_common.mojo `ArchiveLoad`).
Formats here:

  mojolearn-randomforest-1 (and its -parallel-groves-1 form)   RandomForest*, DecisionTree*
  mojolearn-extratrees-1 (and its -parallel-groves-1 form)     ExtraTrees*
  mojolearn-iforest-2 (save, load), mojolearn-iforest-1 (load) IsolationForest

The three tree families share one member body (core/forest_member_run.mojo `fm_member`): NEW word [9] 1 for the
parallel_groves engine; blocks FAMILY offsets int32 1 x (trees + 1), + 1 colid int32 1 x nodes, + 2 quesval float32
1 x nodes, + 3 left_child int32 1 x nodes, + 4 leaves float32 nodes x outputs, SCALARS float64 [features, trees,
nodes, outputs, classes, n_meta, meta...] (ExtraTrees' fitted depth cap, max depth and max features at meta 2 .. 4,
bindings/member_tree_boundary_door.mojo `_tree_pack_views`). The groves form of a tag is the engine word; its file
carries the numeric mode. Once per save or load; nothing per row.
"""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    NativeArchivePlan, native_archive_public_forest_plan, native_archive_public_iforest_plan,
    native_archive_public_iforest_tail, ARCHIVE_FOREST_OFFSETS, ARCHIVE_FOREST_COLID, ARCHIVE_FOREST_QUESVAL,
    ARCHIVE_FOREST_LEFT, ARCHIVE_FOREST_LEAVES, ARCHIVE_FOREST_CLASSES, ARCHIVE_FOREST_FEATURES, ARCHIVE_FOREST_TREES,
    ARCHIVE_FOREST_OUTPUTS, ARCHIVE_FOREST_DEPTH_CAP, ARCHIVE_FOREST_MAX_DEPTH, ARCHIVE_FOREST_MAX_FEATURES,
)
from core.native_archive_writer import native_archive_forest_members, native_archive_iforest_members
from core.native_archive_write import NativeArchiveMember, archive_string
from core.member_abi import MemberPlan, MemberMatrix, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_F32
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block, archive_view_member, archive_word, archive_word_int,
    archive_is_fast, archive_f64_at, archive_fitted, archive_c_refusal, archive_saved_text, archive_block_of,
    archive_block_f64, archive_mode_of_plan, archive_value_int, archive_value_float, archive_value_bool,
    archive_value_text, archive_value_none, archive_classes_member, archive_load_classes,
)


def _no_tables() -> List[List[String]]:
    return List[List[String]]()


comptime _GROVES_SUFFIX: StaticString = "-parallel-groves-1"


# ---- RandomForest* / DecisionTree* / ExtraTrees* (bindings/archive_schema_native_door.mojo `_typed_save_forest`) ----

def archive_save_forest(plan: MemberPlan, record: MemberSchemaRecord, state: Int,
                        extra: Bool) raises -> List[NativeArchiveMember]:
    """The forest file's members from a fitted C state: classes (a classifier's class table), colid, leaves (flat),
    left_child, numeric_mode (the parallel_groves engine), offsets, quesval; meta [n_features_in_, trees, outputs]
    and, for ExtraTrees, [depth_cap_bound_, max_depth_resolved_, max_features_]."""
    var est = record.name.copy()
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var offsets = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var colid = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 1, est)
    var quesval = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 2, est)
    var left = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 3, est)
    var leaves = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 4, est)
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var groves = archive_word(record, 9) != 0.0
    var admitted = List[NativeArchiveMember]()
    if est.endswith("Classifier"):
        admitted.append(archive_classes_member(plan, record, state, String("classes")))
    admitted.append(archive_view_member(String("colid"), colid, [colid.rows * colid.cols]))
    admitted.append(archive_view_member(String("leaves"), leaves, [leaves.rows * leaves.cols]))
    admitted.append(archive_view_member(String("left_child"), left, [left.rows * left.cols]))
    if groves:
        admitted.append(archive_string(String("numeric_mode"),
                                       String("fast") if archive_is_fast(plan) else String("identical")))
    admitted.append(archive_view_member(String("offsets"), offsets, [offsets.rows * offsets.cols]))
    admitted.append(archive_view_member(String("quesval"), quesval, [quesval.rows * quesval.cols]))
    var meta: List[Int] = [Int(archive_f64_at(scalars, 0, est)), Int(archive_f64_at(scalars, 1, est)),
                           Int(archive_f64_at(scalars, 3, est))]
    if extra:
        meta.append(Int(archive_f64_at(scalars, 8, est)))
        meta.append(Int(archive_f64_at(scalars, 9, est)))
        meta.append(Int(archive_f64_at(scalars, 10, est)))
    return native_archive_forest_members(admitted^, est, extra, groves, meta)


def archive_load_forest(members: List[NativeArchiveDecoded], tag: String) raises -> ArchiveLoad:
    """RandomForest* / DecisionTree* / ExtraTrees*.load through C (`native_archive_public_forest_plan`, the class the
    file names): inference_engine as the tag says (Python's load sets 'parallel_groves' or 'sequential'), the five
    model arrays, the scalars (ExtraTrees' three fitted words in the meta slots its export uses), a classifier's
    classes."""
    var saved = archive_saved_text(members, String("estimator"))
    var extra = tag.startswith("mojolearn-extratrees-1")
    var groves = tag.endswith(String(_GROVES_SUFFIX))
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_public_forest_plan(members, False, 0, saved, String(""), groves, extra)
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var load = ArchiveLoad(saved.copy())
    # a groves file carries its numeric mode; a sequential one none (Python's load keeps the class default): the
    # library's own (-1, MEMBER_ROUTE_MODE_DEFAULT)
    load.mode = archive_mode_of_plan(plan.flags) if groves else -1
    load.put(String("inference_engine"), archive_value_text(String("parallel_groves") if groves else String("sequential")))
    var features = plan.ints[ARCHIVE_FOREST_FEATURES]
    var trees = plan.ints[ARCHIVE_FOREST_TREES]
    var outputs = plan.ints[ARCHIVE_FOREST_OUTPUTS]
    ref colid = members[plan.blocks[ARCHIVE_FOREST_COLID]]
    var nodes = colid.layout.count
    var classifier = saved.endswith("Classifier")
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.blocks[ARCHIVE_FOREST_OFFSETS]], 1,
                                members[plan.blocks[ARCHIVE_FOREST_OFFSETS]].layout.count))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 1, colid, 1, nodes))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 2, members[plan.blocks[ARCHIVE_FOREST_QUESVAL]], 1,
                                members[plan.blocks[ARCHIVE_FOREST_QUESVAL]].layout.count))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 3, members[plan.blocks[ARCHIVE_FOREST_LEFT]], 1,
                                members[plan.blocks[ARCHIVE_FOREST_LEFT]].layout.count))
    ref leaves = members[plan.blocks[ARCHIVE_FOREST_LEAVES]]
    var leaf_rows = leaves.layout.count // outputs if outputs > 0 else 0
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 4, leaves, leaf_rows, outputs))
    var scalars: List[Float64] = [Float64(features), Float64(trees), Float64(nodes), Float64(outputs),
                                  Float64(outputs) if classifier else 0.0]
    if extra:
        # the export's metadata words as an ExtraTrees fit writes them (meta 2 .. 4 the three fitted words)
        scalars.append(6.0)
        scalars.append(0.0)
        scalars.append(0.0)
        scalars.append(Float64(plan.ints[ARCHIVE_FOREST_DEPTH_CAP]))
        scalars.append(Float64(plan.ints[ARCHIVE_FOREST_MAX_DEPTH]))
        scalars.append(Float64(plan.ints[ARCHIVE_FOREST_MAX_FEATURES]))
        scalars.append(0.0)
    else:
        scalars.append(0.0)
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    if classifier:
        var classes = plan.blocks[ARCHIVE_FOREST_CLASSES]
        if classes < 0:
            raise Error("mojolearn: the model bytes hold a " + saved + " with no classes member")
        load.classes = outputs
        archive_load_classes(load, members[classes])
    # (lane AUDIT-P3-S1) the forest file holds the five model arrays and meta only: the loaded Python model has no
    # feature_importances_ and no out-of-bag attributes (bindings/host_archive_native_door.mojo:2082-2142 sets
    # neither), so they are refused in its words after the load (each name the class's schema lists)
    load.not_held(String("feature_importances_"))
    load.not_held(String("oob_score_"))
    load.not_held(String("oob_decision_function_") if classifier else String("oob_prediction_"))
    load.fitted_shape(features, 1, outputs if classifier else 0)
    return load^


# ---- IsolationForest (`mojolearn-iforest-2`; bindings/mojolearn/_iforest_impl.py, the save schema) ----
#
# The member (isolation_forest/isolation_forest_member.mojo): NEW words [1] n_estimators, [2] max_samples mode (0
# 'auto', 1 an int, 2 a fraction), [3] its int, [4] its fraction, [5] max_depth (-1 None), [6] max_features mode
# (0 a fraction, 1 an int), [7] its int, [8] its fraction, [9] bootstrap, [10] random_state, [11] contamination
# 'auto', [12] contamination; blocks SCALARS float64 [offset_, max_samples_, n_features_in_], FAMILY tree offsets
# int32, + 1 feature int32, + 2 threshold float32, + 3 left int32, + 4 right int32 (1 x nodes each).
# The file: ints <i8 [n_estimators, max_samples mode, max_samples int, max_depth, max_features mode, max_features
# int, bootstrap, seed, contamination auto, n_features_in_, max_samples_], reals <f8 [max_samples fraction,
# max_features fraction, contamination, offset_], node_feature, node_left, node_right, node_threshold,
# tree_offsets.

def archive_save_iforest(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var offsets = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var feature = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 1, est)
    var threshold = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 2, est)
    var left = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 3, est)
    var right = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 4, est)
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_view_member(String("node_feature"), feature, [feature.rows * feature.cols]))
    admitted.append(archive_view_member(String("node_left"), left, [left.rows * left.cols]))
    admitted.append(archive_view_member(String("node_right"), right, [right.rows * right.cols]))
    admitted.append(archive_view_member(String("node_threshold"), threshold, [threshold.rows * threshold.cols]))
    admitted.append(archive_view_member(String("tree_offsets"), offsets, [offsets.rows * offsets.cols]))
    var ints: List[Int] = [
        archive_word_int(record, 1), archive_word_int(record, 2), archive_word_int(record, 3),
        archive_word_int(record, 5), archive_word_int(record, 6), archive_word_int(record, 7),
        1 if archive_word(record, 9) != 0.0 else 0, archive_word_int(record, 10),
        1 if archive_word(record, 11) != 0.0 else 0, Int(archive_f64_at(scalars, 2, est)),
        Int(archive_f64_at(scalars, 1, est)),
    ]
    # Python's OWN FIELDS, not the NEW words (lane AUDIT-P3-S1): `_validate_params` stores _max_samples_frac 1.0
    # unless max_samples is a fraction (mode 2) and _max_features_frac 1.0 unless max_features is a fraction (mode
    # 0) (bindings/trees_public_iforest_door.mojo:129-146, :160-172); the schema's int forms write no fraction
    # word (core/schema/isolation_forest.json max_samples {"2": 1, "3": value}, max_features {"6": 1, "7": value}),
    # so a word read would save whatever word 4 / 8 held. The int words (3, 7), max_depth -1 for None (word 5,
    # "none": -1), the seed 0 for None (word 10, "none": 0) and contamination 0.0 for 'auto' (word 12) are already
    # Python's values (:129-189)
    var samples_frac = archive_word(record, 4) if archive_word_int(record, 2) == 2 else 1.0
    var features_frac = archive_word(record, 8) if archive_word_int(record, 6) == 0 else 1.0
    var reals: List[Float64] = [samples_frac, features_frac, archive_word(record, 12),
                                archive_f64_at(scalars, 0, est)]
    return native_archive_iforest_members(admitted^, est, archive_is_fast(plan), ints, reals)


def archive_load_iforest(members: List[NativeArchiveDecoded], forest: Bool) raises -> ArchiveLoad:
    """IsolationForest.load through C: the knobs as Python's load sets them (n_estimators, max_samples, max_depth,
    max_features, bootstrap, contamination, random_state; the constructor's checks run on them at construction),
    then the fitted forest (format 2) imported, or (format 1, which holds the training matrix) the state fit on the
    saved rows with the saved settings and seed, as the Python package's loaded model fits them at its first
    score."""
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_public_iforest_plan(members)
        native_archive_public_iforest_tail(members, plan, False, 0, forest)
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var saved = archive_saved_text(members, String("estimator"))
    if saved == "HostIsolationForest":
        saved = String("IsolationForest")  # the historical explicit CPU save's class name (the Python loader's alias)
    var load = ArchiveLoad(saved^)
    load.mode = archive_mode_of_plan(plan.flags)
    ref w = plan.ints
    load.put(String("n_estimators"), archive_value_int(w[0]))
    if w[1] == 0:
        load.put(String("max_samples"), archive_value_text(String("auto")))
    elif w[1] == 1:
        load.put(String("max_samples"), archive_value_int(w[2]))
    else:
        load.put(String("max_samples"), archive_value_float(plan.reals[0]))
    load.put(String("max_depth"), archive_value_none() if w[3] == -1 else archive_value_int(w[3]))
    load.put(String("max_features"), archive_value_int(w[5]) if w[4] == 1 else archive_value_float(plan.reals[1]))
    load.put(String("bootstrap"), archive_value_bool(w[6] != 0))
    load.put(String("contamination"), archive_value_text(String("auto")) if w[8] != 0 else archive_value_float(plan.reals[2]))
    load.put(String("random_state"), archive_value_int(w[7]))
    var nf = w[9]
    if not forest:
        ref x = members[plan.blocks[0]]
        if len(x.layout.shape) != 2:  # UNTRUSTED (lane AUDIT-P3-S1): the rows' rank before its first extent is read
            raise Error("ValueError: mojolearn: the model bytes hold training rows of rank "
                + String(len(x.layout.shape)) + "; an IsolationForest file holds a matrix")
        load.fit_rows.append(archive_block_of(0, x, x.layout.shape[0], nf))
        load.fitted_shape(nf, 1, 0)
        return load^
    for i in range(5):  # driver-loop: over the five forest members (tree_offsets, node_feature, threshold, left, right)
        ref part = members[plan.blocks[i]]
        load.block(archive_block_of(MEMBER_BLOCK_FAMILY + _iforest_block(i), part, 1, part.layout.count))
    var scalars: List[Float64] = [plan.reals[3], Float64(w[10]), Float64(nf)]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.fitted_shape(nf, 1, 0)
    return load^


def _iforest_block(part: Int) -> Int:
    """The member block (past FAMILY) of the reader's part `part` (tree_offsets, node_feature, node_threshold,
    node_left, node_right): offsets 0, feature 1, threshold 2, left 3, right 4."""
    return part
