# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL FILES OF THE KERNEL SVM MEMBERS (lane AUDIT-P3-S1, 2026-12-06; was refused in words by lane P3-S1:
docs/plans/C_LIBRARY_PASS3_SPEC.md section 6): `mojolearn-svc-1` (SVC) and `mojolearn-svr-1` (SVR). SAVE through
the ONE writer Python's save calls (core/native_archive_writer.mojo `native_archive_svc_members` /
`native_archive_svr_members`), LOAD through the ONE reader Python's load calls (core/native_archive_reader.mojo
`native_archive_svm_plan`, `_class`, `_tail`) into core/archive_member_common.mojo `ArchiveLoad`.

THE TWO MAPS, each composed of two maps the Python package already makes (so the bits are its bits):
  file -> state   the Python load's fields (bindings/host_archive_native_door.mojo `host_archive_svm` :1800-1925,
                  `host_archive_svm_ovo` :1699-1797), then the Python package's own import of those fields into the
                  member (bindings/member_kernel_svm_boundary_door.mojo `kernel_svm_member_state` :411-614, query
                  False: every block, strict sigmoid words)
  state -> file   the Python fit's fields from the member (`kernel_svm_member_pack` :245-343), then the Python save's
                  members (bindings/archive_schema_native_door.mojo `_typed_save_svc` :2325-, `_typed_save_svr`
                  :1907-1940)

The member (svm/kernel_svm_member.mojo): NEW words [1] kernel code, [2] degree, [3] coef0, [4] gamma kind, [5] gamma,
[6] C, [7] tol, [8] epsilon (SVR), [9] max_iter, [10] nochange_steps, [11] cache_size, [12] probability, [13]
decision_function_shape (0 'ovr', 1 'ovo'), [14] break_ties; blocks SCALARS float64 [kind, classes, gamma, machines,
total supports, features, label0, label1, probability], INTERCEPT float32 1 x machines, FAMILY support_ int32,
+1 support_vectors_ float32 total x features, +2 dual_coef_ float32 (1 or classes-1) x total, +3 n_support int32,
+4 n_iter int32 1 x machines, +5 the machine table float64 machines x 4 [i, j, bias, supports], +6 the sigmoid words
float64 1 x 2 x pairs, and per machine q FAMILY+16+3q its duals, +17+3q its support rows, +18+3q its support.

Once per save or load; the pair walks are over the k (k - 1) / 2 machines and the one-vs-one layout's support rows
(the reader's own walk, `_archive_svm_ovo`), never per call or per row of any other operation. Python-free.
"""
from std.memory import bitcast
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    NativeArchivePlan, native_archive_svm_plan, native_archive_svm_class, native_archive_svm_tail,
    ARCHIVE_SVM_POLY, ARCHIVE_SVM_OVO, ARCHIVE_SVM_BREAK_TIES, ARCHIVE_SVM_OVR, ARCHIVE_SVM_DUAL,
    ARCHIVE_SVM_VECTORS, ARCHIVE_SVM_SUPPORT, ARCHIVE_SVM_INTERCEPT, ARCHIVE_SVM_CLASSES, ARCHIVE_SVM_PROB,
    ARCHIVE_SVM_PAIR_B, ARCHIVE_SVM_PAIR_SUPPORT, ARCHIVE_SVM_PAIR_DUAL, ARCHIVE_SVM_PAIR_SV, ARCHIVE_SVM_AT_PROB,
    ARCHIVE_SVM_AT_LABELS, ARCHIVE_SVM_AT_PAIRS, ARCHIVE_SVM_AT_BIAS, ARCHIVE_SVM_AT_LAYOUT, ARCHIVE_SVM_N_SV,
    ARCHIVE_SVM_TOTAL, ARCHIVE_SVM_K, archive_f32,
)
from core.native_archive_reader import archive_has, archive_member  # w520-s2: the optional fit words
from core.native_archive_writer import native_archive_svc_members, native_archive_svr_members
from core.native_archive_reader import archive_exact, archive_f64  # lane w732: NuSVC's nu
from core.native_archive_writer import archive_f64_words
from core.native_archive_writer import archive_add_named  # w520-s2: the optional fit words, in name order
from core.native_archive_write import NativeArchiveMember, archive_string, archive_owned, archive_uint
from core.host_archive_impl import host_archive_svc_gather
from core.abi.abi_core import (
    MemberPlan, MemberMatrix, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_FAMILY,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE
from core.member_schema_text import schema_float_repr, schema_repr_text, schema_parse_float
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block, archive_view_member, archive_named_value, archive_word,
    archive_word_int, archive_is_fast, archive_f64_at, archive_fitted, archive_c_refusal, archive_c_ancestry,
    archive_saved_text, archive_block_of, archive_block_f64, archive_mode_of_plan, archive_value_int,
    archive_value_float, archive_value_text, archive_value_bool, archive_classes_member, archive_load_classes,
)

# svm/kernel_svm_member.mojo's block numbers (its `_B_*`, restated: that file's names are private)
comptime _B_SUPPORT = MEMBER_BLOCK_FAMILY
comptime _B_VECTORS = MEMBER_BLOCK_FAMILY + 1
comptime _B_DUAL = MEMBER_BLOCK_FAMILY + 2
comptime _B_N_SUPPORT = MEMBER_BLOCK_FAMILY + 3
comptime _B_N_ITER = MEMBER_BLOCK_FAMILY + 4
comptime _B_MACHINES = MEMBER_BLOCK_FAMILY + 5
comptime _B_PROB = MEMBER_BLOCK_FAMILY + 6
comptime _B_MACHINE0 = MEMBER_BLOCK_FAMILY + 16

#: The nu classes (member kinds 2 and 3; lane w732): SVC's and SVR's formats with nu for C (SVC) or epsilon (SVR).
comptime _NU_SVC = "NuSVC"
comptime _NU_SVR = "NuSVR"

#: The kernel codes of NEW word 1 (core/schema/kernel_svm.json `kernel` spellings: 5 'tanimoto', 6 'minmax', served on
#: the C path since lane M-SVM pass 3; lane fix-classical: they were missing here, so a state made by code had no name).
comptime _KERNEL_NAMES: StaticString = "linear,poly,rbf,sigmoid,precomputed,tanimoto,minmax"


def _no_tables() -> List[List[String]]:
    return List[List[String]]()


def _kernel_text(record: MemberSchemaRecord) raises -> String:
    """`_hp_kernel`: the kernel name as validated (`kernel.lower()`, bindings/svc_kernel_params_unpack.mojo:86-87)."""
    var value = archive_named_value(record, String("kernel"))
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.lower()
    var names = String(_KERNEL_NAMES).split(",")
    var code = archive_word_int(record, 1)
    if code < 0 or code >= len(names):
        raise Error("ValueError: mojolearn " + record.name + ".save: kernel code " + String(code)
            + " has no saved name")
    return String(names[code])


def _fingerprint_kernel_refuse(est: String, kernel: String) raises:
    """A model fitted with kernel='tanimoto' / 'minmax' is not saved: its state is the fingerprint rows and their Gram
    matrix, which the format (`mojolearn-svc-1` / `-svr-1`: support_vectors as n_features_in_ float columns, a
    precomputed kernel read as one) does not store. Refused in the words of the k-NN estimators' fingerprint save
    (neighbors/archive_member_neighbors.mojo `_fingerprint_refuse`, origin/main's). lane fix-classical (smoke
    2afcec3334: the minmax SVR's file was written as a precomputed kernel and its load refused "support_vectors shape
    (12, 3) is not (12, 12)"). Once per save."""
    if kernel == "tanimoto" or kernel == "minmax":
        raise Error("ValueError: mojolearn: save does not store a model fitted on a fingerprint kernel ('tanimoto', "
            + "'minmax') of " + est + "; keep the fingerprints and call fit again")


def _gamma_text(record: MemberSchemaRecord) raises -> String:
    """`_hp_gamma` as the save's `str` step writes it (`_schema_text_member`: str() of the validated value): 'auto' /
    'scale' lower-cased, or the repr of `float(gamma)` (bindings/svc_kernel_params_unpack.mojo:94-107)."""
    var value = archive_named_value(record, String("gamma"))
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.lower()
    if value.kind == SCHEMA_VALUE_NONE:
        raise Error("ValueError: mojolearn " + record.name + ".save: gamma holds None, which the format does not give")
    return schema_float_repr(value.number)


def _poly(kernel: String) -> Bool:
    return kernel == "poly" or kernel == "sigmoid"


def _i32_at(view: MemberMatrix, index: Int, est: String) raises -> Int:
    """Element `index` (row-major) of an int32 host view."""
    if view.dtype != MEMBER_I32 or index < 0 or index >= view.rows * view.cols:
        raise Error("RuntimeError: mojolearn core: " + est + "'s model file reads int32 word " + String(index)
            + " of a block of " + String(view.rows) + " x " + String(view.cols))
    var cols = view.cols if view.cols > 0 else 1
    var at = view.data + (view.offset * view.stride + (index // cols) * view.stride + index % cols) * 4
    return Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[])


def _append_dense(mut bytes: List[UInt8], view: MemberMatrix, width: Int, est: String) raises:
    """A dense host view's words appended in row-major order (the save's `concat` step: C-order elements joined)."""
    var count = view.rows * view.cols
    if count == 0:
        return
    if view.stride != view.cols and view.rows > 1:
        raise Error("RuntimeError: mojolearn core: " + est + "'s machine block is strided; the model file joins "
            + "dense blocks")
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=view.data + view.offset * view.stride * width)
    var at = len(bytes)
    bytes.resize(at + count * width, 0)
    for b in range(count * width):  # small-loop(one machine's words, once per save)
        bytes[at + b] = src[unsafe_offset=b]


# ---- SAVE ----

def archive_save_svc(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """SVC.save's members from a fitted C state (`_typed_save_svc`, in its order): the binary model's arrays, or the
    one-vs-one model's top-level arrays and its pair members; labels, hyper, meta, coef0 (poly / sigmoid), prob_ab
    (probability), shape and break_ties (one-vs-one)."""
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var k = Int(archive_f64_at(scalars, 1, est))
    var machines = Int(archive_f64_at(scalars, 3, est))
    var total = Int(archive_f64_at(scalars, 4, est))
    var nf = Int(archive_f64_at(scalars, 5, est))
    var probability = archive_f64_at(scalars, 8, est) != 0.0
    var kernel = _kernel_text(record)
    _fingerprint_kernel_refuse(record.name, kernel)
    var multi = machines > 1
    var support = archive_block(plan, state, _B_SUPPORT, est)
    var vectors = archive_block(plan, state, _B_VECTORS, est)
    var dual = archive_block(plan, state, _B_DUAL, est)
    var intercept = archive_block(plan, state, MEMBER_BLOCK_INTERCEPT, est)
    var n_iter = archive_block(plan, state, _B_N_ITER, est)
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_classes_member(plan, record, state, String("classes")))
    admitted.append(archive_view_member(String("dual_coef"), dual, [dual.rows, dual.cols]))
    admitted.append(archive_string(String("gamma"), _gamma_text(record)))
    admitted.append(archive_view_member(String("intercept"), intercept, [intercept.rows * intercept.cols]))
    admitted.append(archive_string(String("kernel"), kernel))
    var labels: List[Float64] = [archive_f64_at(scalars, 6, est), archive_f64_at(scalars, 7, est)]
    var meta = List[Int]()
    var break_ties = List[Int]()
    if multi:
        # the one-vs-one block (`_typed_save_svc` "multi"): labels [0, 1], meta [n_features_in_, support_ rows, the
        # pairs' n_iter summed, max_iter, nochange_steps, degree], the pair rows and blocks joined in pair order
        labels = [0.0, 1.0]
        var table = archive_block(plan, state, _B_MACHINES, est)
        var pair_b = List[UInt8]()
        var pair_meta = List[UInt8]()
        var pair_support = List[UInt8]()
        var pair_dual = List[UInt8]()
        var pair_sv = List[UInt8]()
        var iterations = 0
        for q in range(machines):  # driver-loop: over the class pairs (one fitted machine each), once per save
            var rows = Int(archive_f64_at(table, 4 * q + 3, est))
            var its = _i32_at(n_iter, q, est)
            iterations += its
            archive_uint(pair_b, UInt64(bitcast[DType.uint32](Float32(archive_f64_at(table, 4 * q + 2, est)))), 4)
            var words: List[Int] = [Int(archive_f64_at(table, 4 * q, est)), Int(archive_f64_at(table, 4 * q + 1, est)),
                                    rows, its]
            for w in range(4):  # small-loop(a pair's four meta words)
                archive_uint(pair_meta, bitcast[DType.uint64](Int64(words[w])), 8)
            _append_dense(pair_dual, archive_block(plan, state, _B_MACHINE0 + 3 * q, est), 4, est)
            _append_dense(pair_sv, archive_block(plan, state, _B_MACHINE0 + 3 * q + 1, est), 4, est)
            var pair_rows = archive_block(plan, state, _B_MACHINE0 + 3 * q + 2, est)
            if pair_rows.rows * pair_rows.cols != rows:
                raise Error("RuntimeError: mojolearn core: " + est + " pair " + String(q) + " holds no support "
                    + "indices to save")
            _append_dense(pair_support, pair_rows, 4, est)
        admitted.append(archive_owned(String("pair_b"), String("<f4"), List[Int](length=1, fill=machines), 4,
                                      pair_b^))
        admitted.append(archive_owned(String("pair_dual"), String("<f4"), List[Int](length=1, fill=len(pair_dual) // 4),
                                      4, pair_dual^))
        admitted.append(archive_owned(String("pair_meta"), String("<i8"), List[Int](length=1, fill=4 * machines), 8,
                                      pair_meta^))
        admitted.append(archive_owned(String("pair_support"), String("<i4"),
                                      List[Int](length=1, fill=len(pair_support) // 4), 4, pair_support^))
        admitted.append(archive_owned(String("pair_sv"), String("<f4"), List[Int](length=1, fill=len(pair_sv) // 4), 4,
                                      pair_sv^))
        meta = [nf, support.rows * support.cols, iterations, archive_word_int(record, 9), archive_word_int(record, 10),
                archive_word_int(record, 2)]
        break_ties.append(1 if archive_word(record, 14) != 0.0 else 0)
    else:
        meta = [nf, total, _i32_at(n_iter, 0, est), archive_word_int(record, 9), archive_word_int(record, 10),
                archive_word_int(record, 2)]
    if probability:
        var prob = archive_block(plan, state, _B_PROB, est)
        admitted.append(archive_view_member(String("prob_ab"), prob, [prob.rows * prob.cols]))
    if multi:
        # `decision_function_shape` as the field holds it (the save's `str` step): the given text
        var shape = archive_named_value(record, String("decision_function_shape"))
        var text = shape.text.copy() if shape.kind == SCHEMA_VALUE_TEXT else (
            String("ovo") if archive_word(record, 13) != 0.0 else String("ovr"))
        admitted.append(archive_string(String("shape"), text))
    admitted.append(archive_view_member(String("support"), support, [support.rows * support.cols]))
    admitted.append(archive_view_member(String("support_vectors"), vectors, [vectors.rows, vectors.cols]))
    var hyper: List[Float64] = [archive_word(record, 6), archive_word(record, 7), archive_word(record, 11),
                                archive_f64_at(scalars, 2, est)]
    var coef0 = List[Float64]()
    if _poly(kernel):
        coef0.append(archive_word(record, 3))
    if est == _NU_SVC:
        # lane w732: NuSVC's nu, an optional member of the format (its C, hyper[0], is the solver's 1)
        var nu: List[Float64] = [archive_word(record, 8)]
        archive_add_named(admitted, archive_f64_words("nu", nu))
    _ = k
    _fit_words_members(admitted, plan, state, est, True)
    return native_archive_svc_members(admitted^, est, archive_is_fast(plan), labels, hyper, meta, coef0, break_ties)


def archive_save_svr(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """SVR.save's members from a fitted C state (`_typed_save_svr`): dual_coef, gamma, intercept, kernel, support,
    support_vectors; hyper [C, epsilon (NuSVR: nu, its NEW word 8), tol, cache_size, _gamma], meta [n_features_in_, n_support_, n_iter_,
    max_iter, nochange_steps], kernel_params [degree, coef0] (poly / sigmoid)."""
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var total = Int(archive_f64_at(scalars, 4, est))
    var nf = Int(archive_f64_at(scalars, 5, est))
    var kernel = _kernel_text(record)
    _fingerprint_kernel_refuse(record.name, kernel)
    var support = archive_block(plan, state, _B_SUPPORT, est)
    var vectors = archive_block(plan, state, _B_VECTORS, est)
    var dual = archive_block(plan, state, _B_DUAL, est)
    var intercept = archive_block(plan, state, MEMBER_BLOCK_INTERCEPT, est)
    var n_iter = archive_block(plan, state, _B_N_ITER, est)
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_view_member(String("dual_coef"), dual, [dual.rows, dual.cols]))
    admitted.append(archive_string(String("gamma"), _gamma_text(record)))
    admitted.append(archive_view_member(String("intercept"), intercept, [intercept.rows * intercept.cols]))
    admitted.append(archive_string(String("kernel"), kernel))
    admitted.append(archive_view_member(String("support"), support, [support.rows * support.cols]))
    admitted.append(archive_view_member(String("support_vectors"), vectors, [vectors.rows, vectors.cols]))
    var hyper: List[Float64] = [archive_word(record, 6), archive_word(record, 8), archive_word(record, 7),
                                archive_word(record, 11), archive_f64_at(scalars, 2, est)]
    var meta: List[Int] = [nf, total, _i32_at(n_iter, 0, est), archive_word_int(record, 9), archive_word_int(record, 10)]
    var kernel_params = List[Float64]()
    if _poly(kernel):
        kernel_params.append(archive_word(record, 2))
        kernel_params.append(archive_word(record, 3))
    _fit_words_members(admitted, plan, state, est, False)
    return native_archive_svr_members(admitted^, est, archive_is_fast(plan), hyper, meta, kernel_params)


# w520-s2: shape_fit_ and SVC's class_weight_ (svm/kernel_svm_member.mojo KSVM_BLOCK_SHAPE_FIT / _CLASS_WEIGHT, by name)
# as two OPTIONAL members of the file ("shape_fit" <i8 [2], "class_weight" <f8 [classes]), placed in name order; a
# state that holds none (loaded from a file without them) writes none, and a file without them loads as before.
comptime _KSVM_SHAPE_FIT = MEMBER_BLOCK_FAMILY + 8
comptime _KSVM_CLASS_WEIGHT = MEMBER_BLOCK_FAMILY + 9


def _fit_words_members(mut admitted: List[NativeArchiveMember], plan: MemberPlan, state: Int, est: String,
                       classifier: Bool):
    """The optional members of the fit's words; once per save, a refused export (none held) writes nothing."""
    try:
        var shape = archive_block(plan, state, _KSVM_SHAPE_FIT, est)
        archive_add_named(admitted, archive_view_member(String("shape_fit"), shape, [2]))
        if classifier:
            var weights = archive_block(plan, state, _KSVM_CLASS_WEIGHT, est)
            archive_add_named(admitted, archive_view_member(String("class_weight"), weights,
                                                            [weights.rows * weights.cols]))
    except:
        pass


def _fit_words_after(mut load: ArchiveLoad, members: List[NativeArchiveDecoded]) raises:
    """A file's optional shape_fit / class_weight members as blocks imported after the completion (ArchiveLoad.after),
    so the loaded state answers shape_fit_ and class_weight_ as the fitted one did. Once per load."""
    if archive_has(members, "shape_fit"):
        var at = archive_member(members, "shape_fit")
        load.after.append(archive_block_of(_KSVM_SHAPE_FIT, members[at], 1, 2))
    if archive_has(members, "class_weight"):
        var at = archive_member(members, "class_weight")
        load.after.append(archive_block_of(_KSVM_CLASS_WEIGHT, members[at], 1, members[at].layout.count))


# ---- LOAD ----

def _saved_nu(members: List[NativeArchiveDecoded]) raises -> Float64:
    """NuSVC's nu (the optional member "nu", one float64). The constructor by name checks its range."""
    var at = 0
    try:
        at = archive_exact(members, "nu", "<f8")
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    if members[at].layout.count != 1:
        raise Error("ValueError: this model file's nu must hold one float64")
    return archive_f64(members[at], 0)


def _python_float(text: String) raises -> Float64:
    """`float(text)` of a saved gamma text (core/member_schema_text.mojo `schema_parse_float`: the core's one body of
    Python's float() of a str), refused in Python's words when it is not a number."""
    var parsed = schema_parse_float(text)
    if not parsed.ok:
        raise Error("ValueError: could not convert string to float: " + schema_repr_text(text))
    return parsed.number


def _slice(block: Int, member: NativeArchiveDecoded, first: Int, rows: Int, cols: Int, width: Int,
           dtype: Int) -> ArchiveBlock:
    """Words [first, first + rows * cols) of a flat C-order member (a pair's part of a joined pair member) as a rows x
    cols import block, borrowed in place. `first` is a WORD offset (lane w16-rest: it was a row offset multiplied by
    the block's own cols, so every pair after the first read its duals and support indices `rows` times too far into
    the joined members: a loaded one-vs-one SVC decided otherwise and a precomputed one gathered out of range,
    parity_b_svc). The reader bounded every pair block against its member (`_archive_svm_block`)."""
    return ArchiveBlock(block, member.layout.payload.address + first * width if rows * cols > 0 else 0, rows,
                        cols, dtype)


def _i32_block(block: Int, words: List[Int]) -> ArchiveBlock:
    var bytes = List[UInt8](capacity=4 * len(words))
    for i in range(len(words)):  # small-loop(a block of the model's counts, once per load)
        archive_uint(bytes, UInt64(UInt32(Int32(words[i]))), 4)
    return ArchiveBlock(block, 1, len(words), MEMBER_I32, bytes^)


def archive_load_svm(members: List[NativeArchiveDecoded], index: Int, classifier: Bool) raises -> ArchiveLoad:
    """SVC.load / SVR.load through C: the reader's three parts in Python's order (the construction by name runs the
    constructor's `_validate_params` between the second and the third, as the Python load runs it there), then the
    member's blocks as the Python package's import of the loaded fields makes them."""
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_svm_plan(members, False, 0, classifier)
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var saved = archive_saved_text(members, String("estimator"))
    var gamma_setting = archive_saved_text(members, String("gamma"))
    var kernel = archive_saved_text(members, String("kernel"))
    var hyper_count = 4 if classifier else 5
    var poly = (plan.flags & ARCHIVE_SVM_POLY) != 0
    # the constructor's values as the Python load publishes them (host_archive_svm :1821-1857)
    var degree = plan.ints[5] if classifier else 3
    var coef0 = 0.0
    if poly:
        if classifier:
            coef0 = plan.reals[hyper_count]
        else:
            degree = Int(plan.reals[hyper_count])  # int() of the saved float: toward zero
            coef0 = plan.reals[hyper_count + 1]
    var gamma_given = archive_value_text(gamma_setting)
    if gamma_setting != "auto" and gamma_setting != "scale":
        gamma_given = archive_value_float(_python_float(gamma_setting))
    try:
        native_archive_svm_class(members, plan, False, 0, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var load = ArchiveLoad(saved.copy())
    load.mode = archive_mode_of_plan(plan.flags)
    load.put(String("kernel"), archive_value_text(kernel))
    load.put(String("degree"), archive_value_int(degree))
    load.put(String("gamma"), gamma_given^)
    load.put(String("coef0"), archive_value_float(coef0))
    if classifier:
        if saved == _NU_SVC:
            load.put(String("nu"), archive_value_float(_saved_nu(members)))  # it has no C
        else:
            load.put(String("C"), archive_value_float(plan.reals[0]))
        load.put(String("tol"), archive_value_float(plan.reals[1]))
        load.put(String("cache_size"), archive_value_float(plan.reals[2]))
    else:
        load.put(String("tol"), archive_value_float(plan.reals[2]))
        load.put(String("C"), archive_value_float(plan.reals[0]))
        load.put(String("nu") if saved == _NU_SVR else String("epsilon"), archive_value_float(plan.reals[1]))
        load.put(String("cache_size"), archive_value_float(plan.reals[3]))
    load.put(String("max_iter"), archive_value_int(plan.ints[3]))
    load.put(String("nochange_steps"), archive_value_int(plan.ints[4]))
    var nf = plan.ints[0]
    var n = plan.ints[1]
    try:
        native_archive_svm_tail(members, plan, False, 0, classifier, kernel.lower() == "precomputed")
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var ovo = classifier and (plan.flags & ARCHIVE_SVM_OVO) != 0
    var prob_words = List[Float64]()
    if classifier and plan.blocks[ARCHIVE_SVM_PROB] >= 0:
        # `_prob_ab` is the saved words' pairs (count // 2 of them: host_archive_svm :1872-1897), read strictly by
        # the Python package's import (`_prob_words`, strict): two words a pair
        var count = members[plan.blocks[ARCHIVE_SVM_PROB]].layout.count
        var at_prob = plan.blocks[ARCHIVE_SVM_AT_PROB]
        for i in range(2 * (count // 2)):  # small-loop(the saved sigmoid words, once per load)
            prob_words.append(plan.reals[at_prob + i])
        load.put(String("probability"), archive_value_bool(True))
    var gamma = plan.reals[3] if classifier else plan.reals[4]
    # the member kind of the scalars block (svm/kernel_svm_member.mojo KINDS)
    var kind = 0.0 if classifier else 1.0
    if saved == _NU_SVC or saved == _NU_SVR:
        kind += 2.0
    if ovo:
        var ovr = (plan.flags & ARCHIVE_SVM_OVR) != 0
        load.put(String("decision_function_shape"), archive_value_text(String("ovr") if ovr else String("ovo")))
        load.put(String("break_ties"), archive_value_bool((plan.flags & ARCHIVE_SVM_BREAK_TIES) != 0 and ovr))
        _load_ovo(load, members, plan, kind, nf, gamma, prob_words)
    else:
        _load_binary(load, members, plan, classifier, kind, nf, n, gamma, prob_words)
    if classifier:
        archive_load_classes(load, members[plan.blocks[ARCHIVE_SVM_CLASSES]])
        load.classes = load.labels_count
        load.fitted_shape(nf, 1, load.labels_count)
    else:
        load.fitted_shape(nf, 1, 0)
    _fit_words_after(load, members)  # w520-s2: shape_fit_ / class_weight_ when the file holds them
    return load^


def _load_binary(mut load: ArchiveLoad, members: List[NativeArchiveDecoded], plan: NativeArchivePlan,
                 classifier: Bool, kind: Float64, nf: Int, n: Int, gamma: Float64, prob_words: List[Float64]) raises:
    """A binary SVC or an SVR: one machine (kernel_svm_member_state, `pairs is None`, :460-464, :541-550)."""
    var label0 = 0.0
    var label1 = 0.0
    if classifier:
        var at = plan.blocks[ARCHIVE_SVM_AT_LABELS]
        label0 = plan.reals[at]
        label1 = plan.reals[at + 1]
    var classes = 2 if classifier else 0
    var probability = len(prob_words) > 0
    var scalars: List[Float64] = [kind, Float64(classes), gamma, 1.0, Float64(n), Float64(nf),
                                  label0, label1, 1.0 if probability else 0.0]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    # the machine table: [0, 1 (a classifier's pair) / 0, intercept_[0] as the bias, its supports]
    var intercept = archive_f32(members[plan.blocks[ARCHIVE_SVM_INTERCEPT]], 0)
    var table: List[Float64] = [0.0, 1.0 if classifier else 0.0, intercept, Float64(n)]
    load.block(_f64_block(_B_MACHINES, table, 1, 4))
    if probability:
        load.block(archive_block_f64(_B_PROB, prob_words))
    if n > 0:
        load.block(archive_block_of(_B_MACHINE0, members[plan.blocks[ARCHIVE_SVM_DUAL]], 1, n))
        load.block(archive_block_of(_B_MACHINE0 + 1, members[plan.blocks[ARCHIVE_SVM_VECTORS]], n, nf))
        load.block(archive_block_of(_B_MACHINE0 + 2, members[plan.blocks[ARCHIVE_SVM_SUPPORT]], 1, n))
    # n_iter_ (meta[2]): the member's completion rebuilds the one machine's public words from its table, whose
    # iteration count an import cannot carry (svm/kernel_svm_member.mojo `_binary_layout`: 0), so it is imported
    # AFTER the completion (ArchiveLoad.after) and the loaded state answers the file's n_iter_, as Python's does
    var iterations: List[Int] = [plan.ints[2]]
    load.after.append(_i32_block(_B_N_ITER, iterations))


def _f64_block(block: Int, words: List[Float64], rows: Int, cols: Int) -> ArchiveBlock:
    var bytes = List[UInt8](capacity=8 * len(words))
    for i in range(len(words)):  # small-loop(a small float64 table, once per load)
        archive_uint(bytes, bitcast[DType.uint64](words[i]), 8)
    return ArchiveBlock(block, rows, cols, MEMBER_F64, bytes^)


def _load_ovo(mut load: ArchiveLoad, members: List[NativeArchiveDecoded], plan: NativeArchivePlan, kind: Float64,
              nf: Int, gamma: Float64, prob_words: List[Float64]) raises:
    """A one-vs-one SVC: the pair machines and `_set_ovo`'s public layout the reader computed
    (host_archive_svm_ovo :1699-1797, then kernel_svm_member_state's multiclass import :565-601)."""
    var k = plan.blocks[ARCHIVE_SVM_K]
    var total = plan.blocks[ARCHIVE_SVM_TOTAL]
    var n_sv = plan.blocks[ARCHIVE_SVM_N_SV]
    var pairs = k * (k - 1) // 2
    var at_pairs = plan.blocks[ARCHIVE_SVM_AT_PAIRS]
    var at_bias = plan.blocks[ARCHIVE_SVM_AT_BIAS]
    var probability = len(prob_words) > 0
    var scalars: List[Float64] = [kind, Float64(k), gamma, Float64(pairs), Float64(n_sv), Float64(nf), 0.0, 1.0,
                                  1.0 if probability else 0.0]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    var table = List[Float64](length=4 * pairs, fill=0.0)
    var q = 0
    for i in range(k):  # driver-loop: over the class pairs, in the saved order
        for j in range(i + 1, k):  # driver-loop: over the class pairs, in the saved order
            table[4 * q] = Float64(i)
            table[4 * q + 1] = Float64(j)
            table[4 * q + 2] = plan.reals[at_bias + q]
            table[4 * q + 3] = Float64(plan.ints[at_pairs + 2 * q])
            q += 1
    load.block(_f64_block(_B_MACHINES, table, pairs, 4))
    if probability:
        load.block(archive_block_f64(_B_PROB, prob_words))
    ref dual = members[plan.blocks[ARCHIVE_SVM_PAIR_DUAL]]
    ref vectors = members[plan.blocks[ARCHIVE_SVM_PAIR_SV]]
    ref support = members[plan.blocks[ARCHIVE_SVM_PAIR_SUPPORT]]
    var offset = 0
    var bias = List[Float64](capacity=pairs)
    var iterations = List[Int](capacity=pairs)
    for p in range(pairs):  # driver-loop: over the pair machines (their three blocks each)
        var rows = plan.ints[at_pairs + 2 * p]
        iterations.append(plan.ints[at_pairs + 2 * p + 1])
        bias.append(plan.reals[at_bias + p])
        if rows > 0:
            # `offset` counts the support rows of the pairs before this one: the duals and indices one word each, the
            # support rows nf words each
            load.block(_slice(_B_MACHINE0 + 3 * p, dual, offset, 1, rows, 4, MEMBER_F32))
            load.block(_slice(_B_MACHINE0 + 3 * p + 1, vectors, offset * nf, rows, nf, 4, MEMBER_F32))
            load.block(_slice(_B_MACHINE0 + 3 * p + 2, support, offset, 1, rows, 4, MEMBER_I32))
        offset += rows
    # `_set_ovo`'s layout (the reader's `plan.words`: support_ n_sv, n_support_ k, dual_coef_ (k - 1) x n_sv float32
    # bits) and support_vectors_ gathered by support index (`host_archive_svc_gather`, the Python load's own body)
    var at = plan.blocks[ARCHIVE_SVM_AT_LAYOUT]
    if n_sv > 0:
        var support_bytes = List[UInt8](capacity=4 * n_sv)
        for t in range(n_sv):  # small-loop(the layout's support rows, once per load)
            archive_uint(support_bytes, UInt64(plan.words[at + t]), 4)
        var gathered = List[UInt8](length=4 * n_sv * nf, fill=0)
        host_archive_svc_gather(support.layout.payload.address, total, vectors.layout.payload.address, nf,
                                Int(support_bytes.unsafe_ptr()), n_sv, Int(gathered.unsafe_ptr()))
        var dual_bytes = List[UInt8](capacity=4 * (k - 1) * n_sv)
        for t in range((k - 1) * n_sv):  # small-loop(the layout's dual words, once per load)
            archive_uint(dual_bytes, UInt64(plan.words[at + n_sv + k + t]), 4)
        load.block(ArchiveBlock(_B_SUPPORT, 1, n_sv, MEMBER_I32, support_bytes^))
        load.block(ArchiveBlock(_B_VECTORS, n_sv, nf, MEMBER_F32, gathered^))
        load.block(ArchiveBlock(_B_DUAL, k - 1, n_sv, MEMBER_F32, dual_bytes^))
    # intercept_ = -float32(b) per pair; n_support_ the layout's counts; n_iter_ the pairs' iteration counts
    var intercept_bytes = List[UInt8](capacity=4 * pairs)
    for p in range(pairs):  # small-loop(the pairs' intercepts, once per load)
        archive_uint(intercept_bytes, UInt64(bitcast[DType.uint32](-Float32(bias[p]))), 4)
    load.block(ArchiveBlock(MEMBER_BLOCK_INTERCEPT, 1, pairs, MEMBER_F32, intercept_bytes^))
    var counts = List[Int](capacity=k)
    for c in range(k):  # small-loop(the classes' support counts)
        counts.append(Int(plan.words[at + n_sv + c]))
    load.block(_i32_block(_B_N_SUPPORT, counts))
    load.block(_i32_block(_B_N_ITER, iterations))
