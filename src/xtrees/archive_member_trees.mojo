# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
carries the numeric mode. Once per save or load; nothing per row. (Audit w665a: a forest file also holds the
optional `importance_accumulator` <f8 (features,), what a warm_start fit of the loaded forest continues.)
"""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    NativeArchivePlan, native_archive_public_forest_plan, native_archive_public_iforest_plan,
    native_archive_public_iforest_tail, ARCHIVE_FOREST_OFFSETS, ARCHIVE_FOREST_COLID, ARCHIVE_FOREST_QUESVAL,
    ARCHIVE_FOREST_LEFT, ARCHIVE_FOREST_LEAVES, ARCHIVE_FOREST_CLASSES, ARCHIVE_FOREST_FEATURES, ARCHIVE_FOREST_TREES,
    ARCHIVE_FOREST_OUTPUTS, ARCHIVE_FOREST_DEPTH_CAP, ARCHIVE_FOREST_MAX_DEPTH, ARCHIVE_FOREST_MAX_FEATURES,
)
from core.native_archive_writer import (
    native_archive_forest_members, native_archive_iforest_members, archive_add_named, archive_f64_words,
)
from core.native_archive_write import NativeArchiveMember, archive_string
from core.member_abi import (
    MemberPlan, MemberMatrix, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_F32, MEMBER_BLOCK_FEATURE_IMPORTANCES,
    MEMBER_I64,
)
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_module import archive_params_text_except, archive_put_params
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block, archive_view_member, archive_word, archive_word_int,
    archive_is_fast, archive_f64_at, archive_fitted, archive_c_refusal, archive_saved_text, archive_block_of,
    archive_block_f64, archive_mode_of_plan, archive_value_int, archive_value_float, archive_value_bool,
    archive_value_text, archive_value_none, archive_classes_member, archive_load_classes, archive_i64_vector,
)
from core.native_archive_reader import archive_i64, archive_f64
from core.checked_size import checked_mul
from ensemble.forest_member_flags import FM_BLOCK_NODE_COUNTS
from ensemble.forest_member_flags import FM_BLOCK_IMP_ACC  # (audit w665a) `importance_accumulator`
from ensemble.forest_member_flags import FM_BLOCK_NODE_MOMENTS, FM_BLOCK_TREE_IMPORTANCES  # (lane w695)


def _no_tables() -> List[List[String]]:
    return List[List[String]]()


#: the forest member's out-of-bag blocks (ensemble/forest_member_run.mojo FM_BLOCK_OOB / FM_BLOCK_OOB_SCORE: the
#: outputs rows x columns float64 and the score, one float64 word), named here as the member's ABI words
comptime _FM_BLOCK_OOB = MEMBER_BLOCK_FAMILY + 5
comptime _FM_BLOCK_OOB_SCORE = MEMBER_BLOCK_FAMILY + 6


comptime _GROVES_SUFFIX: StaticString = "-parallel-groves-1"

#: the forest member's per-output class counts (ensemble/forest_member_run.mojo FM_BLOCK_CLASSES_PER_OUTPUT, lane
#: trees-multioutput), named here as the member's ABI word as the out-of-bag blocks are
comptime _FM_BLOCK_CLASSES_PER_OUTPUT = MEMBER_BLOCK_FAMILY + 23


def _multi_output_classes(mut admitted: List[NativeArchiveMember], record: MemberSchemaRecord,
                          per_output: MemberMatrix) raises:
    """A multi-output classifier's class table (lane trees-multioutput), the k-NN file's form
    (neighbors/archive_member_neighbors.mojo): `class_counts` <i8 (outputs,), then `classes` <i8 (the counts' sum,),
    each output's classes in turn: the record's integer labels of that output (lane labels-2d keeps one table per
    output), or for a fit on class codes each output's declared codes 0 .. k-1 (the file is then marked `class_codes`
    by core/archive_member_common.mojo `archive_mark_class_codes`). Real or str labels of several outputs are refused
    in words (the loader restores several outputs' tables as int64 only). Once per save."""
    var n_out = per_output.rows * per_output.cols
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=per_output.data)
    var counts = List[Int](capacity=n_out)
    var classes = List[Int]()
    var codes_fit = len(record.labels) == 0
    if not codes_fit and len(record.labels) != n_out:
        raise Error("RuntimeError: mojolearn core: a multi-output classifier keeps " + String(len(record.labels))
            + " class tables for " + String(n_out) + " outputs")
    for o in range(n_out):  # small-loop(the outputs, once per save)
        var k = Int(words[o])
        counts.append(k)
        if codes_fit:
            for c in range(k):  # small-loop(one output's declared codes)
                classes.append(c)
            continue
        ref kept = record.labels[o]
        if kept.is_text() or kept.dtype != MEMBER_I64:
            raise Error("ValueError: mojolearn: save stores a multi-output classifier's integer class labels; this "
                + "model was fit on " + (String("str") if kept.is_text() else String("real")) + " labels")
        if kept.count() != k:
            raise Error("RuntimeError: mojolearn core: output " + String(o) + " keeps " + String(kept.count())
                + " classes for a count of " + String(k))
        var labels = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kept.address())
        for c in range(k):  # small-loop(one output's classes, once per save)
            classes.append(Int(labels[c]))
    admitted.append(archive_i64_vector(String("class_counts"), counts))
    admitted.append(archive_i64_vector(String("classes"), classes))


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
        # THE MULTI-OUTPUT CLASSIFIER (lane trees-multioutput): its per-output class counts block (int64 1 x outputs;
        # Python's None, no words, for one output) decides the class table's form: `class_counts` and every
        # output's classes in turn, else the one table as before (a one-output file is unchanged)
        var per_output = _held_view(plan, state, _FM_BLOCK_CLASSES_PER_OUTPUT)
        if per_output.dtype == MEMBER_I64 and per_output.rows * per_output.cols >= 2:
            _multi_output_classes(admitted, record, per_output)
        else:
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
    var file = native_archive_forest_members(admitted^, est, extra, groves, meta)
    _add_fitted_rest(file, plan, record, state)
    # (lane w695) THE SCALARS' EXPORT METADATA WORDS (SCALARS words 6 .., the fit's export metadata: [trees, outputs,
    # the RF notice mask or ExtraTrees' fitted depth cap, ...]) as the fit kept them: `export_meta` <f8 (n_meta,).
    # The first verify run (local-units-r9: 35 forest lanes refused "the model file's save and load answer digest X,
    # the fitted state Y (differs: estimators_[u].fitted[0], ...)") found a loaded forest's scalars rebuilt with no
    # metadata (RandomForest*, DecisionTree*) or ExtraTrees' words 0 and 1 zeroed, so every estimators_ item, whose
    # scalars are the forest's (ensemble/forest_member_run.mojo FM_BLOCK_ESTIMATORS part 1), answered another state.
    # OPTIONAL ON READ (`archive_load_forest`). Once per save; nothing per row or per tree
    var n_meta = scalars.rows * scalars.cols - 6
    if n_meta > 0:
        var words = List[Float64](capacity=n_meta)
        for k in range(n_meta):  # small-loop(the export's metadata words, at most XF_META_MAX, once per save)
            words.append(archive_f64_at(scalars, 6 + k, est))
        archive_add_named(file, archive_f64_words(String("export_meta"), words))
    return file^


# lane fix-trees-meta (smoke 2afcec3334: 205 tree lanes refused "the model file's save and load answer digest X, the
# fitted state Y"; lanes with different settings loaded to ONE digest): the forest and GBDT files held the model arrays
# only, so a loaded state had the class's default settings and no feature_importances_ / out-of-bag attributes, and
# its member digest (core/member_digest.mojo: the fitted attributes and the settings) was another than the fitted
# state's. The files now also hold the record's construct values (`params`, the module file's text:
# core/archive_member_module.mojo `archive_params_text`) and the hashed fitted attributes the fit kept: the loaded
# state answers what the saved one answered. A file without `params` (an older save) is refused in words, never read
# with default settings (audit fix-trees-meta). Once per save or load; nothing per row or per tree.

def _held_view(plan: MemberPlan, state: Int, block: Int) raises -> MemberMatrix:
    """Block `block` of the fitted state as a host view, or an empty view when the member answers AttributeError (the
    fit kept no such output: no importances, no out-of-bag outputs)."""
    # (audit fix-trees-meta) one return after the try: no `return` inside `try` (a compile risk the lane named)
    var view = MemberMatrix()
    try:
        view = archive_block(plan, state, block, String(""))
    except error:
        if not String(error).startswith("AttributeError:"):
            raise error^
    return view


def _add_fitted_rest(mut file: List[NativeArchiveMember], plan: MemberPlan, record: MemberSchemaRecord,
                     state: Int) raises:
    """The forest file's `params` and, when the fit kept them, `feature_importances` <f4 (d,), `oob` <f8 (rows, cols)
    and `oob_score` <f8 (1,), each at its name's place."""
    # inference_engine is carried by the format tag and always put from it by the load (`archive_load_forest`): left
    # out of the text (lane roundtrip-trees: the text held it only when the fit was given it, the loaded state always,
    # so a loaded forest saved again wrote one line more)
    archive_add_named(file, archive_string(String("params"),
                                           archive_params_text_except(record, False, String("inference_engine"))))
    var imp = _held_view(plan, state, MEMBER_BLOCK_FEATURE_IMPORTANCES)
    if imp.given() and imp.rows * imp.cols > 0:
        archive_add_named(file, archive_view_member(String("feature_importances"), imp, [imp.rows * imp.cols]))
    # THE NODE COUNTS (ensemble/forest_member_flags.mojo FM_BLOCK_NODE_COUNTS): `n_node_samples` <i4 (nodes,), each
    # node's training row count, when the state holds them (every fit keeps them; a state loaded from an older file
    # holds none and saves none). OPTIONAL ON READ: a file without it loads; its TreeExplainer without data refuses
    var node_counts = _held_view(plan, state, FM_BLOCK_NODE_COUNTS)
    if node_counts.given() and node_counts.rows * node_counts.cols > 0:
        archive_add_named(file, archive_view_member(String("n_node_samples"), node_counts,
                                                    [node_counts.rows * node_counts.cols]))
    # (audit w665a) THE IMPORTANCE ACCUMULATOR (ensemble/forest_member_flags.mojo FM_BLOCK_IMP_ACC):
    # `importance_accumulator` <f8 (features,), the soft binary64 words of the forest's importance sum, when the state
    # holds it (every fitted forest does at its first importances read). OPTIONAL ON READ: a file without it loads; its
    # forest refuses only a warm_start fit that adds trees (feature_importances_ over every tree continues from it)
    var acc = _held_view(plan, state, FM_BLOCK_IMP_ACC)
    if acc.given() and acc.rows * acc.cols > 0:
        archive_add_named(file, archive_view_member(String("importance_accumulator"), acc, [acc.rows * acc.cols]))
    # (lane w695) tree_'s NODE MOMENTS (ensemble/forest_member_flags.mojo FM_BLOCK_NODE_MOMENTS, which its note says is
    # "saved in the model file" and was not): `node_moments` <f8 (nodes, 4), a regressor fitted on t >= 2 targets
    # (nodes, 2 + 2 t) (lane w702; the member's own shape is written), when the state holds them (every fit keeps them), and EACH TREE'S IMPORTANCES (FM_BLOCK_TREE_IMPORTANCES: estimators_[u].feature_importances_, folded
    # from the fit's split gains at the first read, which no file holds): `tree_importances` <f4 (trees, features).
    # The first verify run (local-units-r9) refused every DecisionTree* round trip "(differs: -tree_[0], ...)" and
    # every forest's "(differs: estimators_[u].fitted[7], estimators_[u].fitted[8], ...)": a loaded model had no
    # tree_ and its trees no importances. OPTIONAL ON READ (`_load_fitted_rest`). Once per save
    var moments = _held_view(plan, state, FM_BLOCK_NODE_MOMENTS)
    if moments.given() and moments.rows * moments.cols > 0:
        archive_add_named(file, archive_view_member(String("node_moments"), moments, [moments.rows, moments.cols]))
    var tree_imp = _held_view(plan, state, FM_BLOCK_TREE_IMPORTANCES)
    if tree_imp.given() and tree_imp.rows * tree_imp.cols > 0:
        archive_add_named(file, archive_view_member(String("tree_importances"), tree_imp,
                                                    [tree_imp.rows, tree_imp.cols]))
    var score = _held_view(plan, state, _FM_BLOCK_OOB_SCORE)
    if score.given() and score.rows * score.cols == 1:
        var oob = _held_view(plan, state, _FM_BLOCK_OOB)
        if oob.given() and oob.rows * oob.cols > 0:
            archive_add_named(file, archive_view_member(String("oob"), oob, [oob.rows, oob.cols]))
        archive_add_named(file, archive_view_member(String("oob_score"), score, [1]))


def _member_at(members: List[NativeArchiveDecoded], name: String) -> Int:
    """The index of member `name` in the file, -1 when the file has none."""
    for i in range(len(members)):  # small-loop(the file's members, once per lookup)
        if members[i].name == name:
            return i
    return -1


def _load_fitted_rest(mut load: ArchiveLoad, members: List[NativeArchiveDecoded], classifier: Bool, saved: String,
                      tag: String) raises:
    """The members `_add_fitted_rest` wrote, put back: the construct values, then the importances and out-of-bag
    blocks (before the SCALARS block, which completes the import); an attribute the fit did not keep is refused
    after the load in Python's words, as before (`ArchiveLoad.not_held`). A file of the older layout (no `params`:
    every save of this layout writes it) is refused in words (audit fix-trees-meta: it would load with the class's
    default settings and no fitted attributes, another model than the one saved; there are no users to migrate)."""
    if _member_at(members, String("params")) < 0:
        raise Error("ValueError: mojolearn: the model bytes hold a " + saved + " saved in the older " + tag
            + " layout without its settings (no params member); this version reads only files that hold them: "
            + "fit and save the model again")
    archive_put_params(load, archive_saved_text(members, String("params")))
    var imp = _member_at(members, String("feature_importances"))
    if imp >= 0:
        load.block(archive_block_of(MEMBER_BLOCK_FEATURE_IMPORTANCES, members[imp], 1, members[imp].layout.count))
    else:
        load.not_held(String("feature_importances_"))
    # THE NODE COUNTS: optional on read (`_add_fitted_rest`); one int32 per node, checked by the completing import
    var node_counts = _member_at(members, String("n_node_samples"))
    if node_counts >= 0:
        if members[node_counts].layout.dtype != "<i4":
            raise Error("ValueError: mojolearn: the model bytes hold n_node_samples that is not int32 ('<i4')")
        load.block(archive_block_of(FM_BLOCK_NODE_COUNTS, members[node_counts], 1, members[node_counts].layout.count))
    # (audit w665a) THE IMPORTANCE ACCUMULATOR: optional on read (`_add_fitted_rest`); float64 words, one a feature,
    # checked by the completing import
    var acc = _member_at(members, String("importance_accumulator"))
    if acc >= 0:
        if members[acc].layout.dtype != "<f8":
            raise Error("ValueError: mojolearn: the model bytes hold an importance_accumulator that is not float64 "
                + "('<f8')")
        load.block(archive_block_of(FM_BLOCK_IMP_ACC, members[acc], 1, members[acc].layout.count))
    # (lane w695) tree_'s NODE MOMENTS and EACH TREE'S IMPORTANCES: optional on read (`_add_fitted_rest`); float64
    # nodes x 4 (nodes x (2 + 2 t) for a regressor's t targets, lane w702; a file that holds such a regressor's in four
    # columns loads, and its tree_.impurity says in words why it has none) and float32 trees x features, their counts checked against the nodes, trees and features by the
    # completing import (ensemble/forest_member_run.mojo `_import`)
    var moments = _member_at(members, String("node_moments"))
    if moments >= 0:
        ref m = members[moments]
        if m.layout.dtype != "<f8" or len(m.layout.shape) != 2:
            raise Error("ValueError: mojolearn: the model bytes hold node_moments that is not a float64 ('<f8') matrix")
        load.block(archive_block_of(FM_BLOCK_NODE_MOMENTS, m, m.layout.shape[0], m.layout.shape[1]))
    var tree_imp = _member_at(members, String("tree_importances"))
    if tree_imp >= 0:
        ref t = members[tree_imp]
        if t.layout.dtype != "<f4" or len(t.layout.shape) != 2:
            raise Error("ValueError: mojolearn: the model bytes hold tree_importances that is not a float32 ('<f4') "
                + "matrix")
        load.block(archive_block_of(FM_BLOCK_TREE_IMPORTANCES, t, t.layout.shape[0], t.layout.shape[1]))
    var score = _member_at(members, String("oob_score"))
    var oob = _member_at(members, String("oob"))
    if score >= 0 and oob >= 0 and len(members[oob].layout.shape) == 2:
        load.block(archive_block_of(_FM_BLOCK_OOB, members[oob], members[oob].layout.shape[0],
                                    members[oob].layout.shape[1]))
        load.block(archive_block_of(_FM_BLOCK_OOB_SCORE, members[score], 1, 1))
    else:
        load.not_held(String("oob_score_"))
        load.not_held(String("oob_decision_function_") if classifier else String("oob_prediction_"))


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
    _load_fitted_rest(load, members, classifier, saved, tag)  # lane fix-trees-meta: settings, importances, out-of-bag
    # THE MULTI-OUTPUT CLASSIFIER (lane trees-multioutput): a file with `class_counts` holds each output's class count;
    # the leaf width `outputs` is then n_outputs x the stride (the largest count, at least 2), the class word the
    # stride. One name scan for every other forest file (which loads as before)
    var counts = List[Int]()
    var counts_at = _member_at(members, String("class_counts")) if classifier else -1
    if counts_at >= 0:
        counts = _multi_output_counts(members[counts_at], outputs, saved)
    var class_word = Float64(outputs) if classifier else 0.0
    if len(counts) > 0:
        class_word = Float64(outputs // len(counts))
    var scalars: List[Float64] = [Float64(features), Float64(trees), Float64(nodes), Float64(outputs), class_word]
    # (lane w695) the fit's export metadata words as saved (`archive_save_forest` `export_meta`), so the loaded scalars
    # are the fitted ones; a file without them builds them as before
    var meta_at = _member_at(members, String("export_meta"))
    if meta_at >= 0:
        ref saved_meta = members[meta_at]
        if saved_meta.layout.dtype != "<f8" or saved_meta.layout.count < 1:
            raise Error("ValueError: mojolearn: the model bytes hold export_meta that is not float64 ('<f8') words")
        scalars.append(Float64(saved_meta.layout.count))
        for k in range(saved_meta.layout.count):  # small-loop(the saved metadata words, once per load)
            scalars.append(archive_f64(saved_meta, k))
    elif extra:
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
        archive_load_classes(load, members[classes])
        if len(counts) > 0:
            # each output's classes in turn (int64, the multi-output save's only form), one table per output at the
            # restore (core/archive_member_entry.mojo through `ArchiveLoad.class_counts`, which the completing import
            # also reads as the member's `call.class_counts`)
            var total = 0
            for o in range(len(counts)):  # small-loop(the saved outputs)
                total += counts[o]
            if load.labels_count != total:
                raise Error("ValueError: mojolearn: the model bytes hold " + String(load.labels_count) + " classes for "
                    + "the " + String(total) + " the class counts name")
            load.classes = 0
            load.class_counts = counts^
            load.fitted_shape(features, len(load.class_counts), 0)
            return load^
        load.classes = outputs
    # (lane AUDIT-P3-S1) an attribute the file does not hold (feature_importances_, the out-of-bag attributes) is
    # refused in Python's words after the load (`_load_fitted_rest`, lane fix-trees-meta: a file that holds them
    # restores them)
    load.fitted_shape(features, 1, outputs if classifier else 0)
    return load^


def _multi_output_counts(member: NativeArchiveDecoded, outputs: Int, saved: String) raises -> List[Int]:
    """A multi-output forest file's `class_counts` (lane trees-multioutput), checked against the leaf width
    (UNTRUSTED bytes: refused in words, never read past): int64, at least two outputs, each count >= 1, and the leaf
    width n_outputs x the stride (the largest count, at least 2). Once per load."""
    var n_out = member.layout.count
    if not (member.layout.kind == 0 and member.layout.dtype == "<i8") or n_out < 2:
        raise Error("ValueError: mojolearn: the model bytes of a " + saved + " hold class_counts that are not two or "
            + "more int64 counts")
    var counts = List[Int](capacity=n_out)
    var stride = 2
    for o in range(n_out):  # small-loop(the saved outputs)
        var k = archive_i64(member, o)
        if k < 1:
            raise Error("ValueError: mojolearn: the model bytes of a " + saved + " name a class count below 1")
        counts.append(k)
        stride = max(stride, k)
    if checked_mul(n_out, stride, "forest class counts") != outputs:  # w463: no wrapped product equals the width
        raise Error("ValueError: mojolearn: the model bytes of a " + saved + " hold " + String(outputs)
            + " leaf values a node for " + String(n_out) + " outputs of at most " + String(stride) + " classes")
    return counts^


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
    # (lane w695b) the fit's row count (the by-name scalars read's word 4; 0 for a state that holds none), saved so
    # the loaded model regenerates estimators_samples_ / estimators_features_ as the fitted one does
    var fit_rows = Int(archive_f64_at(scalars, 4, est))
    return native_archive_iforest_members(admitted^, est, archive_is_fast(plan), ints, reals, fit_rows)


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
    if len(w) > 11:
        # lane w695b: the file holds the fit's row count (its fit_rows member, the reader's ints[11]): imported as the
        # scalars block's fourth word, the loaded state regenerates estimators_samples_ / estimators_features_ from the
        # seed over those rows as the fitted state does (scikit-learn's pickled model answers them), so nothing is
        # declared not held. A file written before it takes the lines below
        var held: List[Float64] = [plan.reals[3], Float64(w[10]), Float64(nf), Float64(w[0]), Float64(w[11])]
        load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, held))
        load.fitted_shape(nf, 1, 0)
        return load^
    var scalars: List[Float64] = [plan.reals[3], Float64(w[10]), Float64(nf)]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    # (lane w695) estimators_features_ / estimators_samples_ are regenerated from the fit's own draw at the read, and a
    # model file holds no draw (core/schema/isolation_forest.json: "not available on a model loaded from a file"): the
    # loaded state declares them not held, refused after the load in Python's words (core/verify_run.mojo
    # `_documented_not_held` lists them). The first verify run (local-units-r9) refused the five IsolationForest round
    # trips "(differs: -estimators_features_[0], ..., -estimators_samples_[0], ...)": the load declared nothing
    load.not_held(String("estimators_features_"))
    load.not_held(String("estimators_samples_"))
    load.fitted_shape(nf, 1, 0)
    return load^


def _iforest_block(part: Int) -> Int:
    """The member block (past FAMILY) of the reader's part `part` (tree_offsets, node_feature, node_threshold,
    node_left, node_right): offsets 0, feature 1, threshold 2, left 3, right 4."""
    return part
