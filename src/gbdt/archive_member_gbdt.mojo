# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL FILE OF THE GBDT MEMBER (lane lack-a2, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md section 6; the
owed work core/archive_member_entry.mojo named for lane M-GBDT): `mojolearn-gbdt-1`, the file GradientBoosting.save
writes (bindings/archive_schema_native_door.mojo `_typed_save_gbdt`, the writer core/native_archive_writer.mojo
`native_archive_gbdt_members`) and GradientBoosting.load reads (bindings/host_archive_native_door.mojo
`host_archive_public_gbdt`, the reader core/native_archive_reader.mojo `native_archive_public_gbdt_plan` / `_meta` /
`_ctr` / `_tail`). One format, one reader, one writer: a file either side writes, the other reads.

Classes: GradientBoosting and the two that inherit its save and load (OrderedRMSE, ExperimentalTwoLevelFeatureFreq),
and (lane fix-trees-meta, 2026-12-09) the scikit-learn-style GradientBoostingClassifier / GradientBoostingRegressor:
the same file of the same member (their learner's loss Logloss / RMSE; the classifier's class table as `classes`).
They refused in the old Python package's words ("GBDT adapter archives are not implemented; pickle retains adapter
state"), an adapter-era refusal with no place in the core: the core verify's round trip was refused for them.

The member (gbdt/gbdt_member.mojo): blocks FAMILY the model text (MEMBER_EXPORT_BYTES: its UTF-8 bytes in place; the
import takes int32 words, four bytes each, zero padded), FAMILY + 2 the category map int64 (0 rows: none), SCALARS
float64 [features, approx_dim, n_classes (0: None), bias, best_iteration, stopped_early, learning_rate, text bytes,
boosting], FEATURE_IMPORTANCES float32 1 x features (0 rows: none; the import takes the public float64 vector).
The file: category_map <i8 (when held), feature_importances <f8 (when held), loss (text), model <u1 (the text's
UTF-8 bytes), meta <i8 [n_features_in_, approx_dim_, n_classes_ or -1, best_iteration_ or -1, stopped_early_],
bias <f8 [bias_], params (the construct values' text, `loss` left out: its own member), fitted <f8 [learning_rate_,
boosting code], and an adapter classifier's classes (lane fix-trees-meta; a file without params / fitted is refused at
the load).

What the loaded model does not hold: fit_loop_ is refused after the load in Python's words (`ArchiveLoad.not_held`);
the curves are empty blocks, as the loaded model's None.

Cost: once per save or load. The save reads the text in place (no copy before the writer's one copy into the file);
the load copies the text once into the int32 words the member's IMPORT takes (the IMPORT copies them once more and
drops them, as for every imported text) and parses the text once for its output dimension (the reader's corruption
check, as the Python loader asked the binding). Nothing per call or per row of any other operation.
"""
from std.memory import bitcast, unsafe_memcpy
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    NativeArchivePlan, native_archive_public_gbdt_plan, native_archive_public_gbdt_meta,
    native_archive_public_gbdt_ctr, native_archive_public_gbdt_tail, ARCHIVE_GBDT_MODEL,
    ARCHIVE_GBDT_CATEGORY_MAP, ARCHIVE_GBDT_IMPORTANCES, ARCHIVE_GBDT_FEATURES, ARCHIVE_GBDT_SAVED_DIM,
    ARCHIVE_GBDT_CLASSES, ARCHIVE_GBDT_BEST, ARCHIVE_GBDT_STOPPED, archive_f64,
)
from core.native_archive_writer import native_archive_gbdt_members, archive_f64_words, archive_add_named
from core.archive_member_module import archive_params_text_except, archive_put_params
from core.native_archive_write import NativeArchiveMember, archive_string
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, MEMBER_OP_EXPORT, MEMBER_EXPORT_BYTES, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_FEATURE_IMPORTANCES, MEMBER_HOME_HOST, MEMBER_F32, MEMBER_F64, MEMBER_I32,
)
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_TEXT, SCHEMA_VALUE_INT
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block, archive_view_member, archive_named_value, archive_is_fast,
    archive_f64_at, archive_fitted, archive_enum_table, archive_c_refusal, archive_saved_text, archive_block_of,
    archive_block_f64, archive_mode_of_plan, archive_value_text, archive_schema_has, archive_classes_member,
    archive_load_classes,
)

comptime _GB_CATEGORY_MAP = MEMBER_BLOCK_FAMILY + 2
comptime _GB_LEARN = MEMBER_BLOCK_FAMILY + 1
comptime _GB_TEST = MEMBER_BLOCK_FAMILY + 3
#: (lane w695) the member's max_features_ and whole out-of-bag curve blocks (gbdt/gbdt_member.mojo
#: GB_BLOCK_MAX_FEATURES, GB_BLOCK_OOB_CURVE), named here as the member's ABI words as the curves are
comptime _GB_MAX_FEATURES = MEMBER_BLOCK_FAMILY + 10
comptime _GB_OOB_CURVE = MEMBER_BLOCK_FAMILY + 33


def archive_gbdt_class(name: String) -> Bool:
    """`name` saves `mojolearn-gbdt-1` (GradientBoosting.save, inherited by its two subclasses, and the two
    scikit-learn-style adapters)."""
    return (name == "GradientBoosting" or name == "OrderedRMSE" or name == "ExperimentalTwoLevelFeatureFreq"
            or archive_gbdt_adapter(name))


def archive_gbdt_adapter(name: String) -> Bool:
    """`name` is a scikit-learn-style GBDT adapter (its learner's loss fixed by the class; the classifier's file
    holds its class table)."""
    return (name == "GradientBoostingClassifier" or name == "GradientBoostingRegressor"
            or name == "HistGradientBoostingClassifier" or name == "HistGradientBoostingRegressor")


def _loss_text(record: MemberSchemaRecord) raises -> String:
    """The `loss` the save writes: GradientBoosting's parameter as given (an int code by its schema spelling); the
    two subclasses fit RMSE (their constructors give GradientBoosting no other loss); the four scikit-learn classes
    their own `loss` parameter as given ('log_loss', 'squared_error', 'absolute_error', 'quantile', 'poisson'; lane
    w520-s4a: it was the learner's Logloss / RMSE, which a load put back as the scikit-learn parameter, a value its
    checks refuse, and a regressor's absolute or quantile loss was saved as RMSE), which the load puts back as that
    parameter (`archive_load_gbdt`)."""
    if archive_gbdt_adapter(record.name):
        var given = archive_named_value(record, String("loss"))
        if given.kind == SCHEMA_VALUE_TEXT:
            return given.text.copy()
        var classifier = record.name == "GradientBoostingClassifier" or record.name == "HistGradientBoostingClassifier"
        return String("log_loss") if classifier else String("squared_error")
    if record.name != "GradientBoosting":
        return String("RMSE")
    var value = archive_named_value(record, String("loss"))
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.copy()
    if value.kind == SCHEMA_VALUE_INT:
        var names = List[String]()
        var codes = List[Int]()
        archive_enum_table(record.index, String("loss"), names, codes)
        for k in range(len(names)):  # small-loop(the loss name table, once per save)
            if codes[k] == Int(value.integer):
                return names[k].copy()
    raise Error("ValueError: mojolearn " + record.name + ".save: loss holds a value whose saved name the format "
        + "does not give")


def _text_view(plan: MemberPlan, state: Int) raises -> MemberMatrix:
    """The model text's UTF-8 bytes in place (MEMBER_EXPORT_BYTES: no int32 copy of the text)."""
    var call = MemberCall(plan.route, state)
    call.block = MEMBER_BLOCK_FAMILY
    call.flags = MEMBER_EXPORT_BYTES
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    if call.dst.given() and call.dst.home != MEMBER_HOME_HOST:
        raise Error("RuntimeError: mojolearn core: the GBDT model text is exported off the host")
    return call.dst


def archive_save_gbdt(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """GradientBoosting.save's members (the writer's order and words) from a fitted C state; an adapter's the same
    (the classifier's class table as `classes`)."""
    var est = record.name.copy()
    archive_fitted(plan, state, String("RuntimeError: mojolearn: save() before fit()"))
    var loss = _loss_text(record)
    # the text before the scalars: its first read may add a model's leaf weights to it (gbdt/gbdt_member.mojo
    # `_full_text`), and the scalars hold its byte count
    var text = _text_view(plan, state)
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var nbytes = Int(archive_f64_at(scalars, 7, est))
    if text.rows * text.cols != nbytes:
        raise Error("RuntimeError: mojolearn core: the GBDT model text is " + String(text.rows * text.cols)
            + " bytes, its scalars say " + String(nbytes))
    var category = archive_block(plan, state, _GB_CATEGORY_MAP, est)
    var importances = archive_block(plan, state, MEMBER_BLOCK_FEATURE_IMPORTANCES, est)
    var admitted = List[NativeArchiveMember]()  # name order: category_map, feature_importances, loss, model
    var words = category.rows * category.cols if category.given() else 0
    if words > 0:
        admitted.append(archive_view_member(String("category_map"), category, [words]))
    var n_imp = importances.rows * importances.cols if importances.given() else 0
    if n_imp > 0:
        # the public float64 vector (Python saves `_feature_importances_`, the float32 words widened exactly)
        if importances.dtype != MEMBER_F32:
            raise Error("RuntimeError: mojolearn core: the GBDT feature importances block is not float32")
        var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=importances.data + importances.offset
                                                         * importances.stride * 4)
        var wide = List[Float64](capacity=n_imp)
        for c in range(n_imp):  # small-loop(one word per input column, once per save)
            wide.append(Float64(src[c]))
        admitted.append(archive_f64_words(String("feature_importances"), wide))
    admitted.append(archive_string(String("loss"), loss))
    # the text's own bytes, `<u1` as Python's `_schema_copy(encoded, "<u1")` writes them, read in place
    admitted.append(NativeArchiveMember(String("model"), String("<u1"), [nbytes], [1], text.data, nbytes, 1,
                                        List[UInt8]()))
    var classes = Int(archive_f64_at(scalars, 2, est))
    var meta: List[Int] = [
        Int(archive_f64_at(scalars, 0, est)), Int(archive_f64_at(scalars, 1, est)), classes if classes > 0 else -1,
        Int(archive_f64_at(scalars, 4, est)), 1 if archive_f64_at(scalars, 5, est) != 0.0 else 0,
    ]
    var file = native_archive_gbdt_members(admitted^, est, archive_is_fast(plan), meta, archive_f64_at(scalars, 3, est))
    # lane fix-trees-meta (smoke 2afcec3334: 166 GBDT lanes refused "the model file's save and load answer digest X,
    # the fitted state Y"): the file held no settings and no learning_rate_ / boosting_type_, so the loaded state
    # answered another member digest (core/member_digest.mojo hashes both and the settings). Now `params` (the record's
    # construct values, the module file's text: core/archive_member_module.mojo `archive_params_text`) and `fitted`
    # <f8 [learning_rate_, boosting code] (SCALARS words 6 and 8); a file without them is refused at the load. Once per save
    # lane roundtrip-trees (smoke 17b5d89640: 190 GBDT lanes refused "the model file saved again from its loaded
    # state differs at byte N" / "holds N bytes"): `loss` is the file's own `loss` member, which the load puts first;
    # written in the text too, the loaded state's keys came back in another order (or with one more), so a loaded
    # model saved again wrote another `params`. Left out of the text (`archive_params_text_except`)
    archive_add_named(file, archive_string(String("params"),
                                           archive_params_text_except(record, False, String("loss"))))
    var fitted: List[Float64] = [archive_f64_at(scalars, 6, est), archive_f64_at(scalars, 8, est)]
    archive_add_named(file, archive_f64_words(String("fitted"), fitted))
    if est == "GradientBoostingClassifier" or est == "HistGradientBoostingClassifier":
        archive_add_named(file, archive_classes_member(plan, record, state, String("classes")))
    _add_fit_record(file, plan, state, est)
    return file^


def _held(plan: MemberPlan, state: Int, block: Int) raises -> MemberMatrix:
    """Block `block` of the fitted state as a host view, or an empty view when the member answers AttributeError (the
    fit kept no such value: no max_features_ for GradientBoosting, no out-of-bag curve without subsample < 1)."""
    var view = MemberMatrix()
    try:
        view = archive_block(plan, state, block, String(""))
    except error:
        if not String(error).startswith("AttributeError:"):
            raise error^
    return view


def _add_fit_record(mut file: List[NativeArchiveMember], plan: MemberPlan, state: Int, est: String) raises:
    """(lane w695) THE FIT'S RECORD the scikit-learn attributes are made from, when the fit kept it: `learn_curve` <f8
    (the training loss of each stage: train_score_), `test_curve` <f8 (the held-out loss of each stage, written only
    for a fit with an eval set: validation_score_), `max_features` <f8 [max_features_] and `oob_curve` <f8 (the
    initial out-of-bag loss and each stage's: oob_improvement_, oob_scores_, oob_score_). The file held none: a loaded
    model's curves were empty blocks, so the first verify run (local-units-r9) refused every GradientBoosting* round
    trip "(differs: -max_features_, train_score_)" and the out-of-bag lanes "(-oob_improvement_, -oob_score_,
    -oob_scores_)". OPTIONAL ON READ (`archive_load_gbdt`). Once per save; the views are the state's words in place."""
    var learn = archive_block(plan, state, _GB_LEARN, est)
    if learn.given() and learn.rows * learn.cols > 0:
        archive_add_named(file, archive_view_member(String("learn_curve"), learn, [learn.rows * learn.cols]))
    var test = archive_block(plan, state, _GB_TEST, est)
    if test.given() and test.rows > 0:
        archive_add_named(file, archive_view_member(String("test_curve"), test, [test.rows * test.cols]))
    var max_features = _held(plan, state, _GB_MAX_FEATURES)
    if max_features.given() and max_features.rows * max_features.cols == 1:
        archive_add_named(file, archive_view_member(String("max_features"), max_features, [1]))
    var oob = _held(plan, state, _GB_OOB_CURVE)
    if oob.given() and oob.rows * oob.cols >= 2:
        archive_add_named(file, archive_view_member(String("oob_curve"), oob, [oob.rows * oob.cols]))


def _load_fit_record(mut load: ArchiveLoad, members: List[NativeArchiveDecoded]) raises:
    """The members `_add_fit_record` wrote, put back as the member's blocks (before the SCALARS block, which completes
    the import): float64 each, checked here for dtype and by the member's import for count. A file without the curves
    loads them empty, as before (the loaded model's None)."""
    var no_curve = List[Float64]()
    var learn = _member_at(members, String("learn_curve"))
    if learn >= 0:
        if members[learn].layout.dtype != "<f8":
            raise Error("ValueError: mojolearn: the model bytes hold a learn_curve that is not float64 ('<f8')")
        load.block(archive_block_of(_GB_LEARN, members[learn], 1, members[learn].layout.count))
    else:
        load.block(archive_block_f64(_GB_LEARN, no_curve))
    var test = _member_at(members, String("test_curve"))
    if test >= 0:
        if members[test].layout.dtype != "<f8":
            raise Error("ValueError: mojolearn: the model bytes hold a test_curve that is not float64 ('<f8')")
        load.block(archive_block_of(_GB_TEST, members[test], 1, members[test].layout.count))
    else:
        load.block(archive_block_f64(_GB_TEST, no_curve))
    var max_features = _member_at(members, String("max_features"))
    if max_features >= 0:
        if members[max_features].layout.dtype != "<f8" or members[max_features].layout.count != 1:
            raise Error("ValueError: mojolearn: the model bytes hold a max_features that is not one float64 word")
        load.block(archive_block_of(_GB_MAX_FEATURES, members[max_features], 1, 1))
    var oob = _member_at(members, String("oob_curve"))
    if oob >= 0:
        if members[oob].layout.dtype != "<f8":
            raise Error("ValueError: mojolearn: the model bytes hold an oob_curve that is not float64 ('<f8')")
        load.block(archive_block_of(_GB_OOB_CURVE, members[oob], 1, members[oob].layout.count))


def _member_at(members: List[NativeArchiveDecoded], name: String) -> Int:
    """The index of member `name` in the file, -1 when the file has none."""
    for i in range(len(members)):  # small-loop(the file's members, once per lookup)
        if members[i].name == name:
            return i
    return -1


def _text_words(member: NativeArchiveDecoded) raises -> ArchiveBlock:
    """The model text member as the member's import block: int32 words, four UTF-8 bytes each, zero padded (one copy,
    in C order: a Fortran-flagged text member is read in its C order, as `archive_block_of` reads it)."""
    var bytes_block = archive_block_of(MEMBER_BLOCK_FAMILY, member, 1, member.layout.count)
    var n = member.layout.count
    var words = (n + 3) // 4
    var owned = List[UInt8](length=max(words, 1) * 4, fill=0)
    if n > 0:
        unsafe_memcpy(dest=owned.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](
            unsafe_from_address=bytes_block.data), count=n)
    _ = bytes_block
    return ArchiveBlock(MEMBER_BLOCK_FAMILY, 1, max(words, 1), MEMBER_I32, owned^)


def archive_load_gbdt(members: List[NativeArchiveDecoded], index: Int, saved: String) raises -> ArchiveLoad:
    """GradientBoosting.load through C: the reader's checks in their order (its refusals' marks filled for a C caller:
    the saving class, the mode, the loss, the model text, meta, bias, category
    map, importances), then the state's named values (the saved loss of a GradientBoosting) and blocks."""
    var tables = List[List[String]]()
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_public_gbdt_plan(members, False, 0, saved, String(""))
        native_archive_public_gbdt_meta(members, plan)
        native_archive_public_gbdt_ctr(members, plan)
        native_archive_public_gbdt_tail(members, plan)
    except error:
        raise Error(archive_c_refusal(String(error), members, tables))
    # (w463a) the saved approx_dim; the model text is parsed ONCE, by the state's import (gbdt/gbdt_member.mojo
    # `_import`), which proves this dimension and n_features_in_ against the text for a file's load and a raw import
    # alike (this load parsed the text a second time before, for its dimension, and checked its input width here)
    var dim = plan.ints[ARCHIVE_GBDT_SAVED_DIM]
    var load = ArchiveLoad(saved.copy())
    var mode = archive_mode_of_plan(plan.flags)
    load.mode = mode if mode >= 0 else 1
    if archive_schema_has(index, String("loss")):
        load.put(String("loss"), archive_value_text(plan.texts[0]))
    # lane fix-trees-meta: the saved construct values (after the loss the file's own member gives) and the fitted
    # learning rate and boosting code, when the file holds them (`archive_save_gbdt`)
    # (audit fix-trees-meta) a file of the older layout (no params / fitted: every save of this layout writes both) is
    # refused in words, never loaded with default settings and no learning_rate_ (another model than the one saved;
    # no users to migrate)
    var at_params = _member_at(members, String("params"))
    var at_fitted = _member_at(members, String("fitted"))
    if at_params < 0 or at_fitted < 0 or members[at_fitted].layout.count != 2:
        raise Error("ValueError: mojolearn: the model bytes hold a " + saved + " saved in the older mojolearn-gbdt-1 "
            + "layout without its settings (no params / fitted member); this version reads only files that hold "
            + "them: fit and save the model again")
    archive_put_params(load, archive_saved_text(members, String("params")))
    var learning_rate = archive_f64(members[at_fitted], 0)
    var boosting = archive_f64(members[at_fitted], 1)
    var features = plan.ints[ARCHIVE_GBDT_FEATURES]
    var classes = plan.ints[ARCHIVE_GBDT_CLASSES]
    ref model = members[plan.blocks[ARCHIVE_GBDT_MODEL]]
    load.block(_text_words(model))
    _load_fit_record(load, members)  # (lane w695) the curves, max_features_ and the out-of-bag curve when saved
    if plan.blocks[ARCHIVE_GBDT_CATEGORY_MAP] >= 0:
        ref category = members[plan.blocks[ARCHIVE_GBDT_CATEGORY_MAP]]
        load.block(archive_block_of(_GB_CATEGORY_MAP, category, 1, category.layout.count))
    if plan.blocks[ARCHIVE_GBDT_IMPORTANCES] >= 0:
        ref imp = members[plan.blocks[ARCHIVE_GBDT_IMPORTANCES]]
        load.block(archive_block_of(MEMBER_BLOCK_FEATURE_IMPORTANCES, imp, 1, imp.layout.count))
    # the scalars last (MEMBER_IMPORT_DONE): learning_rate and boosting from the file's `fitted` member
    var scalars: List[Float64] = [
        Float64(features), Float64(dim), Float64(classes if classes > 0 else 0), plan.reals[0],
        Float64(plan.ints[ARCHIVE_GBDT_BEST]), Float64(plan.ints[ARCHIVE_GBDT_STOPPED]), learning_rate,
        Float64(model.layout.count), boosting,
    ]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.not_held(String("fit_loop_"))
    if saved == "GradientBoostingClassifier" or saved == "HistGradientBoostingClassifier":
        # lane fix-trees-meta: the classifier adapter's class table (`archive_save_gbdt`), restored as its labels
        var at_classes = _member_at(members, String("classes"))
        if at_classes < 0:
            raise Error("mojolearn: the model bytes hold a " + saved + " with no classes member")
        load.classes = members[at_classes].layout.count
        archive_load_classes(load, members[at_classes])
        classes = load.classes
    load.fitted_shape(features, dim, classes if classes > 0 else 0)
    return load^
