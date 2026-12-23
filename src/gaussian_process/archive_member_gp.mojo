# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL FILES OF THE GP MEMBER (lane lack-a2, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md section 6; the owed
work core/archive_member_entry.mojo `archive_pending` named for lane M-GP, now possible: the kernels are C values, the
GP family's SPECIFICATION states, core/schema/gp_kernels.json): `mojolearn-gp-1` (GaussianProcessRegressor) and
`mojolearn.gpc.v1` (GaussianProcessClassifier), the files the Python package writes
(bindings/archive_schema_native_door.mojo `_typed_save_gpr` / `_typed_save_gpc`, the writers
core/native_archive_writer.mojo `native_archive_gpr_members` / `native_archive_gpc_members`) and reads (the readers
core/native_archive_reader.mojo `native_archive_gpr_plan` + `_gpr_class`, `native_archive_gpc_plan` + `_gpc_tail`).

THE SAVED KERNEL: the fitted kernel's postfix node table (kinds: the member's node codes, parameters, per-node length
counts, length scales). On load it becomes a kernel SPECIFICATION state (its canonical words: the root's spec kind,
N, S, F 0, B 0, the table, targets all 0: the saved kernel is fixed, as the Python loaded model's kernel object, which
the file gives no bounds), made from its words (core/member_host_door.mojo `member_host_new_words`), given as the
estimator's `kernel` ESTIMATOR value and freed once the estimator is made (core/archive_member_common.mojo
`ArchiveLoad.spec_*`): the estimator's NEW words then hold exactly the saved table.

The member (gaussian_process/gp_member.mojo): NEW words header 12 (word 1 the regressor's alpha / the classifier's
max_iter_predict, 2 normalize_y, 8 N, 9 S), then kinds[N], parameters[N], lengths[N], scales[S], targets[N], bounds;
REGRESSOR blocks SCALARS (16), FAMILY X_train_, +2 L_, +3 alpha_, +4 node parameters (N f32), +5 length scales
(max(1, S) f32); CLASSIFIER blocks SCALARS (16), FAMILY X_train_, +1 y_train_ (m x n), +2 L_ (m n x n), pi_, W_sr_
(m x n), the node parameters, the length scales, and the binary fits' (lml, n_iter, nb) (m x 3 f64).

What the Python package's loaded regressor does not hold (no training targets in the file): y_train_ is refused after
the load in Python's words (`ArchiveLoad.not_held`).

Cost: once per save or load: the blocks read in place, the small kernel vectors and the per-fit scalars copied once;
nothing per call or row.
"""
from std.memory import bitcast
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_fields import native_archive_field_index
from core.native_archive_reader import (
    NativeArchivePlan, native_archive_gpr_plan, native_archive_gpr_class, native_archive_gpc_plan,
    native_archive_gpc_tail, archive_f64, archive_i32, archive_i64, archive_held,
)
from core.native_archive_writer import (
    native_archive_gpr_members, native_archive_gpc_members, archive_f64_words, archive_i32_words, archive_i64_words,
)
from core.native_archive_write import NativeArchiveMember
from core.member_abi import (
    MemberPlan, MemberMatrix, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_F32, MEMBER_F64,
)
from core.member_families import MEMBER_FAMILY_GP
# lane w55-schema-tables (2026-12-13): the count and each estimator's family and kind from the index, nothing decoded
# (lane w622-untangle-hubs: from the directory, core/member_schema_directory_source.mojo: no list compiled here)
from core.member_schema_directory_source import schema_directory
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block, archive_view_member, archive_is_fast, archive_f64_at, archive_fitted,
    archive_c_refusal, archive_c_ancestry, archive_block_of, archive_block_f64, archive_block_f32,
    archive_mode_of_plan, archive_value_int, archive_value_float, archive_value_bool, archive_word,
    archive_classes_member, archive_load_classes,
)

comptime _B_X = MEMBER_BLOCK_FAMILY
comptime _B_Y = MEMBER_BLOCK_FAMILY + 1
comptime _B_L = MEMBER_BLOCK_FAMILY + 2
comptime _B_DUAL = MEMBER_BLOCK_FAMILY + 3
comptime _B_KPARAMS = MEMBER_BLOCK_FAMILY + 4
comptime _B_KSCALES = MEMBER_BLOCK_FAMILY + 5
comptime _B_PI = MEMBER_BLOCK_FAMILY + 9
comptime _B_WSR = MEMBER_BLOCK_FAMILY + 10
comptime _B_MEMBERS = MEMBER_BLOCK_FAMILY + 11
comptime _B_MODES = MEMBER_BLOCK_FAMILY + 24
comptime _B_CLASS_KERNELS = MEMBER_BLOCK_FAMILY + 25
comptime _B_STATS = MEMBER_BLOCK_FAMILY + 26
comptime _HEADER = 12
comptime _NOT_FITTED: StaticString = "RuntimeError: this estimator is not fitted yet"


def _spec_kind(code: Int) raises -> Int:
    """The member's node code (gaussian_process/checks/kernels.mojo GP_K_*) -> the kernel SPECIFICATION kind of the
    GP family (core/gp_schema.mojo GP_SPEC_*)."""
    if code == 0:
        return 2
    if code == 1:
        return 3
    if code == 2:
        return 4
    if code == 3:
        return 5
    if code == 4:
        return 8
    if code == 5:
        return 9
    if code == 6 or code == 7:
        return code
    raise Error("ValueError: mojolearn: the model bytes hold a kernel node of code " + String(code)
        + ", which names no kernel")


def _spec_index(kind: Int) raises -> Int:
    """The schema estimator of the GP family's specification kind `kind` (one pass over the schema, once per load)."""
    var d = schema_directory()  # lane w622: once, before the pass (the pass reads its digits as before)
    for i in range(d.count):  # small-loop(the schema's estimators, once per load)
        if d.family_at(i) == MEMBER_FAMILY_GP and d.kind_at(i) == kind:
            return i
    raise Error("RuntimeError: mojolearn core: no GP kernel specification of kind " + String(kind))


def _spec_words(kinds: List[Int], params: List[Float64], lengths: List[Int], scales: List[Float64],
                count_scales: Int) raises -> List[Float64]:
    """The canonical words of the saved (fixed) kernel: root spec kind, N, S, F 0, B 0, kinds, parameters, lengths,
    the S length scales, N zero targets (core/gp_schema.mojo THE KERNEL SPECIFICATIONS)."""
    var n = len(kinds)
    if n < 1:
        raise Error("ValueError: mojolearn: the model bytes carry a malformed kernel spec")
    var words = List[Float64](capacity=5 + 4 * n + count_scales)
    words.append(Float64(_spec_kind(kinds[n - 1])))
    words.append(Float64(n))
    words.append(Float64(count_scales))
    words.append(0.0)
    words.append(0.0)
    for i in range(n):  # small-loop(the kernel's nodes, once per load)
        words.append(Float64(kinds[i]))
    for i in range(n):  # small-loop(the kernel's nodes)
        words.append(params[i])
    for i in range(n):  # small-loop(the kernel's nodes)
        words.append(Float64(lengths[i]))
    for j in range(count_scales):  # small-loop(the kernel's length scales)
        words.append(scales[j])
    for _ in range(n):  # small-loop(the kernel's nodes: every target 0, fixed)
        words.append(0.0)
    return words^


def _table_ints(record: MemberSchemaRecord, at: Int, n: Int) raises -> List[Int]:
    var values = List[Int](capacity=n)
    for i in range(n):  # small-loop(the kernel's nodes, once per save)
        values.append(Int(archive_word(record, at + i)))
    return values^


def _widened(view: MemberMatrix, count: Int) -> List[Float64]:
    """`count` float32 words of a dense view, widened exactly."""
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=view.data + view.offset * view.stride * 4)
    var values = List[Float64](capacity=count)
    for i in range(count):  # small-loop(a kernel vector's words, once per save)
        values.append(Float64(src[i]))
    return values^


def _flat_member(name: String, view: MemberMatrix, var shape: List[Int]) raises -> NativeArchiveMember:
    """A DENSE float32 view as a member of `shape` (a reshape of its words, C order), in place."""
    var count = view.rows * view.cols
    var total = 1
    for k in range(len(shape)):  # small-loop(rank)
        total *= shape[k]
    if view.dtype != MEMBER_F32 or total != count or (view.rows > 1 and view.stride != view.cols):
        raise Error("RuntimeError: mojolearn core: model field " + name + " reads a dense float32 block of "
            + String(total) + " words")
    var strides = List[Int](length=len(shape), fill=4)
    var step = 4
    for axis in range(len(shape) - 1, -1, -1):  # small-loop(rank): C-order strides
        strides[axis] = step
        step *= shape[axis]
    return NativeArchiveMember(name.copy(), String("<f4"), shape^, strides^, view.data + view.offset * view.stride * 4,
                               count * 4, 4, List[UInt8]())


def archive_save_gpr(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """GaussianProcessRegressor.save's members (`mojolearn-gp-1`) from a fitted C state."""
    archive_fitted(plan, state, String(_NOT_FITTED))
    var est = record.name.copy()
    var s = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var n = Int(archive_f64_at(s, 1, est))
    var d = Int(archive_f64_at(s, 2, est))
    var nodes = Int(archive_word(record, 8))
    var count_scales = Int(archive_word(record, 9))
    var x = archive_block(plan, state, _B_X, est)
    var factor = archive_block(plan, state, _B_L, est)
    var dual = archive_block(plan, state, _B_DUAL, est)
    var kp = archive_block(plan, state, _B_KPARAMS, est)
    var ks = archive_block(plan, state, _B_KSCALES, est)
    var admitted = List[NativeArchiveMember]()  # name order: L, X_train, alpha, kinds, ls, ls_len, params
    admitted.append(_flat_member(String("L"), factor, [n * n]))
    admitted.append(archive_view_member(String("X_train"), x, [n, d]))
    var outputs = dual.cols  # rows x T
    if outputs > 1:
        admitted.append(_flat_member(String("alpha"), dual, [n, outputs]))
    else:
        admitted.append(_flat_member(String("alpha"), dual, [n]))
    admitted.append(archive_i32_words(String("kinds"), _table_ints(record, _HEADER, nodes)))
    admitted.append(archive_f64_words(String("ls"), _widened(ks, ks.rows * ks.cols)))
    admitted.append(archive_i32_words(String("ls_len"), _table_ints(record, _HEADER + 2 * nodes, nodes)))
    admitted.append(archive_f64_words(String("params"), _widened(kp, nodes)))
    if outputs > 1:
        # several targets (lane w708a): their means, then their deviations, an optional member <f8 [2, T]; a one-target
        # file is the one it always was (reals words 1 and 2)
        admitted.append(archive_view_member(String("y_stats"), archive_block(plan, state, _B_STATS, est), [2, outputs]))
    var ints: List[Int] = [d, Int(archive_f64_at(s, 3, est)), 1 if archive_f64_at(s, 10, est) != 0.0 else 0,
                           count_scales]
    var reals: List[Float64] = [archive_f64_at(s, 11, est), archive_f64_at(s, 8, est), archive_f64_at(s, 9, est),
                                archive_f64_at(s, 7, est)]
    return native_archive_gpr_members(admitted^, est, archive_is_fast(plan), ints, reals)


def archive_load_gpr(members: List[NativeArchiveDecoded], saved: String) raises -> ArchiveLoad:
    """GaussianProcessRegressor.load through C: the reader's checks in their order (its refusals' marks filled for a
    C caller), the saved kernel as a specification state, the named values (normalize_y, alpha) and the blocks."""
    var tables = List[List[String]]()
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_gpr_plan(members)
        native_archive_gpr_class(members, plan, False, 0, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, tables))
    ref b = plan.blocks  # x, factor, dual, kinds, params, lengths, scales
    var d = plan.ints[0]
    var count_scales = plan.ints[3]
    var n = plan.ints[4]
    var nodes = members[b[3]].layout.count
    var kinds = List[Int](capacity=nodes)
    var lengths = List[Int](capacity=nodes)
    var params = List[Float64](capacity=nodes)
    for i in range(nodes):  # small-loop(the saved kernel's nodes, once per load)
        kinds.append(archive_i32(members[b[3]], i))
        lengths.append(archive_i32(members[b[5]], i))
        params.append(archive_f64(members[b[4]], i))
    var stored = members[b[6]].layout.count
    var scales = List[Float64](capacity=stored)
    for j in range(stored):  # small-loop(the saved length scales)
        scales.append(archive_f64(members[b[6]], j))
    var load = ArchiveLoad(saved.copy())
    var mode = archive_mode_of_plan(plan.flags)
    load.mode = mode if mode >= 0 else 1
    var root = _spec_kind(kinds[nodes - 1])
    load.spec_key = String("kernel")
    load.spec_index = _spec_index(root)
    load.spec_words = _spec_words(kinds, params, lengths, scales, count_scales)
    var normalize = plan.ints[2] != 0
    load.put(String("normalize_y"), archive_value_bool(normalize))
    load.put(String("alpha"), archive_value_float(plan.reals[0]))
    var scalars: List[Float64] = [
        0.0, Float64(n), Float64(d), Float64(plan.ints[1]), 0.0, 0.0, 0.0, plan.reals[3], plan.reals[1],
        plan.reals[2], 1.0 if normalize else 0.0, plan.reals[0], 0.0, 0.0, 0.0, Float64(nodes),
    ]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))  # first: the scalars clear the state
    load.block(archive_block_of(_B_X, members[b[0]], n, d))
    load.block(archive_block_of(_B_L, members[b[1]], n, n))
    var outputs = members[b[2]].layout.count // n  # alpha is (n,) or (n, T): the plan checked it
    load.block(archive_block_of(_B_DUAL, members[b[2]], n, outputs))
    if outputs > 1:
        load.block(archive_block_of(_B_STATS, members[b[7]], 2, outputs))
    load.block(archive_block_f32(_B_KPARAMS, params, 1, nodes))
    load.block(archive_block_f32(_B_KSCALES, scales, 1, stored))  # last: MEMBER_IMPORT_DONE
    load.not_held(String("y_train_"))
    # lane roundtrip-rest (smoke 17b5d89640, "(differs: nb_)"): the file holds no Cholesky panel width (its `ints` are
    # n_features_in_, info_, normalize_y_, n_ls), and the Python package's loaded regressor set no nb_
    # (bindings/host_archive_native_door.mojo `host_archive_gpr` at 216b2387dc): refused in Python's words, never the
    # import's placeholder 0 in SCALARS[4]
    load.not_held(String("nb_"))
    # lane fix-classical (smoke 2afcec3334: "no fitted-shape reading for the Gp member family", 3 verify lanes): the
    # loaded state's n_features_in_ (the Gp family keeps the shape its fit saw, core/member_host_surface.mojo
    # `member_host_shape`; an import had none): d features, the target columns, as the fit kept them
    load.fitted_shape(d, outputs, 0)
    return load^


def archive_save_gpc(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """GaussianProcessClassifier.save's members (`mojolearn.gpc.v1`) from a fitted C state."""
    archive_fitted(plan, state, String(_NOT_FITTED))
    var est = record.name.copy()
    var s = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var n = Int(archive_f64_at(s, 1, est))
    var d = Int(archive_f64_at(s, 2, est))
    var k = Int(archive_f64_at(s, 3, est))
    var m = Int(archive_f64_at(s, 4, est))
    var nodes = Int(archive_word(record, 8))
    var count_scales = Int(archive_word(record, 9))
    var x = archive_block(plan, state, _B_X, est)
    var y = archive_block(plan, state, _B_Y, est)
    var factor = archive_block(plan, state, _B_L, est)
    var pi = archive_block(plan, state, _B_PI, est)
    var wsr = archive_block(plan, state, _B_WSR, est)
    var kp = archive_block(plan, state, _B_KPARAMS, est)
    var ks = archive_block(plan, state, _B_KSCALES, est)
    var fits = archive_block(plan, state, _B_MEMBERS, est)
    var lml = List[Float64](capacity=m)
    var n_iter = List[Int](capacity=m)
    var nb = List[Int](capacity=m)
    for u in range(m):  # small-loop(the binary fits' scalars, once per save)
        lml.append(archive_f64_at(fits, 3 * u, est))
        n_iter.append(Int(archive_f64_at(fits, 3 * u + 1, est)))
        nb.append(Int(archive_f64_at(fits, 3 * u + 2, est)))
    var admitted = List[NativeArchiveMember]()  # name order: L, classes, kinds, kparams, lml, ls, ls_len, n_iter,
    #                                             nb, pi, wsr, x, y
    # what a likelihood at a theta left in the state (lane w708a), two optional members <f4: class_kernels, the fits' own
    # kernels, and modes, the mode warm_start continues from. A state without them writes the file it always did
    var own = archive_block(plan, state, _B_CLASS_KERNELS, est)
    var modes = archive_block(plan, state, _B_MODES, est)
    admitted.append(_flat_member(String("L"), factor, [m, n * n]))
    if own.rows > 0:
        admitted.append(_flat_member(String("class_kernels"), own, [m, own.cols]))
    admitted.append(archive_classes_member(plan, record, state, String("classes")))
    admitted.append(archive_i32_words(String("kinds"), _table_ints(record, _HEADER, nodes)))
    admitted.append(_flat_member(String("kparams"), kp, [nodes]))
    admitted.append(archive_f64_words(String("lml"), lml))
    admitted.append(_flat_member(String("ls"), ks, [ks.rows * ks.cols]))
    admitted.append(archive_i32_words(String("ls_len"), _table_ints(record, _HEADER + 2 * nodes, nodes)))
    if modes.rows > 0:
        admitted.append(_flat_member(String("modes"), modes, [m, n]))
    admitted.append(archive_i64_words(String("n_iter"), n_iter))
    admitted.append(archive_i64_words(String("nb"), nb))
    admitted.append(_flat_member(String("pi"), pi, [m, n]))
    if archive_word(record, 2) != 0.0:
        # warm_start=True (lane w706), an optional member <i8 [1]: a file without it (every one written with False or
        # before the parameter) loads as False, so the format keeps its version
        admitted.append(archive_i64_words(String("warm_start"), [1]))
    admitted.append(_flat_member(String("wsr"), wsr, [m, n]))
    admitted.append(archive_view_member(String("x"), x, [n, d]))
    admitted.append(_flat_member(String("y"), y, [m, n]))
    var meta: List[Int] = [n, d, m, Int(archive_word(record, 1)), count_scales, k]
    return native_archive_gpc_members(admitted^, archive_is_fast(plan), meta)


def archive_load_gpc(members: List[NativeArchiveDecoded], saved: String) raises -> ArchiveLoad:
    """GaussianProcessClassifier.load through C: the reader's checks in their order, the saved kernel as a
    specification state, the named value max_iter_predict, the classes restored and the blocks."""
    var tables = List[List[String]]()
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_gpc_plan(members, False, 0)
        native_archive_gpc_tail(members, plan, False, 0, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, tables))
    ref w = plan.ints  # meta (6), kinds (N), lengths (N), n_iter (m), nb (m)
    var n = w[0]
    var d = w[1]
    var m = w[2]
    var max_iter = w[3]
    var count_scales = w[4]
    var k = w[5]
    ref b = plan.blocks  # kinds, parameters, lengths, scales, x, classes, ys, factors, pis, wsrs
    var nodes = members[b[0]].layout.count
    var stored = members[b[3]].layout.count
    var kinds = List[Int](capacity=nodes)
    var lengths = List[Int](capacity=nodes)
    var params = List[Float64](capacity=nodes)
    for i in range(nodes):  # small-loop(the saved kernel's nodes, once per load)
        kinds.append(w[6 + i])
        lengths.append(w[6 + nodes + i])
        params.append(plan.reals[i])
    var scales = List[Float64](capacity=stored)
    for j in range(stored):  # small-loop(the saved length scales)
        scales.append(plan.reals[nodes + j])
    var load = ArchiveLoad(saved.copy())
    var mode = archive_mode_of_plan(plan.flags)
    load.mode = mode if mode >= 0 else 1
    load.spec_key = String("kernel")
    load.spec_index = _spec_index(_spec_kind(kinds[nodes - 1]))
    load.spec_words = _spec_words(kinds, params, lengths, scales, count_scales)
    load.put(String("max_iter_predict"), archive_value_int(max_iter))
    if native_archive_field_index(members, "warm_start") >= 0:
        # lane w706: the optional member of a model made with warm_start=True (`archive_save_gpc`)
        load.put(String("warm_start"),
                 archive_value_bool(archive_i64(members[archive_held(members, "warm_start", "<i8", 1)], 0) != 0))
    var fits = List[Float64](capacity=3 * m)
    for u in range(m):  # small-loop(the binary fits' scalars, once per load)
        fits.append(plan.reals[nodes + stored + u])
        fits.append(Float64(w[6 + 2 * nodes + u]))
        fits.append(Float64(w[6 + 2 * nodes + m + u]))
    var scalars = List[Float64](length=16, fill=0.0)
    scalars[0] = 1.0
    scalars[1] = Float64(n)
    scalars[2] = Float64(d)
    scalars[3] = Float64(k)
    scalars[4] = Float64(m)
    scalars[5] = Float64(max_iter)
    scalars[15] = Float64(nodes)
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))  # first: the scalars lay the state out
    load.block(archive_block_of(_B_X, members[b[4]], n, d))
    load.block(archive_block_of(_B_Y, members[b[6]], m, n))
    load.block(archive_block_of(_B_L, members[b[7]], m * n, n))
    load.block(archive_block_of(_B_PI, members[b[8]], m, n))
    load.block(archive_block_of(_B_WSR, members[b[9]], m, n))
    load.block(archive_block_f32(_B_KPARAMS, params, 1, nodes))
    load.block(archive_block_f32(_B_KSCALES, scales, 1, stored))
    if native_archive_field_index(members, "class_kernels") >= 0:
        var width = nodes + stored
        load.block(archive_block_of(_B_CLASS_KERNELS,
                                    members[archive_held(members, "class_kernels", "<f4", m * width)], m, width))
    if native_archive_field_index(members, "modes") >= 0:
        load.block(archive_block_of(_B_MODES, members[archive_held(members, "modes", "<f4", m * n)], m, n))
    var fit_block = ArchiveBlock(_B_MEMBERS, m, 3, MEMBER_F64, _f64_bytes(fits))
    load.block(fit_block^)  # last: MEMBER_IMPORT_DONE
    load.classes = k
    archive_load_classes(load, members[b[5]])
    # lane fix-classical: the loaded state's fitted shape (d features, the one column of class codes, k classes), as
    # the fit kept it (`archive_load_gpr`'s note)
    load.fitted_shape(d, 1, k)
    return load^


def _f64_bytes(words: List[Float64]) -> List[UInt8]:
    var bytes = List[UInt8](length=8 * len(words), fill=0)
    var dst = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for i in range(len(words)):  # small-loop(the binary fits' scalars, once per load)
        dst[i] = bitcast[DType.uint64](words[i])
    return bytes^
