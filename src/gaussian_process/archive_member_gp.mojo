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
counts, length scales) and, when a hyperparameter is free, which nodes are (`targets`) and their bounds (`bounds`; lane
w723: without them the loaded kernel was fixed, so kernel_.theta and kernel_.bounds came back empty and
log_marginal_likelihood(theta) was refused). Every kernel's nodes are written the same way (lane w737: a
RationalQuadratic, ExpSineSquared, DotProduct or PairwiseKernel holds its hyperparameters among the length scales, an
Exponentiation its exponent as its node's parameter), and a table no kernel writes is refused
(gaussian_process/gp_schema.mojo `gp_kernel_table_malformed`). On load it becomes a kernel SPECIFICATION state (its
canonical words: the root's spec kind, N, S, F, B, the table), made from its words (core/member_host_door.mojo
`member_host_new_words`), given as the estimator's `kernel` ESTIMATOR value and freed once the estimator is made
(core/archive_member_common.mojo `ArchiveLoad.spec_*`): the estimator's NEW words then hold exactly the saved table.

The member (gaussian_process/gp_member.mojo): NEW words header 12 (word 1 the regressor's alpha / the classifier's
max_iter_predict, 2 normalize_y, 8 N, 9 S), then kinds[N], parameters[N], lengths[N], scales[S], targets[N], bounds;
REGRESSOR blocks SCALARS (16), FAMILY X_train_, +2 L_, +3 alpha_, +4 node parameters (N f32), +5 length scales
(max(1, S) f32); CLASSIFIER blocks SCALARS (16), FAMILY X_train_, +1 y_train_ (m x n), +2 L_ (m n x n), pi_, W_sr_
(m x n), the node parameters, the length scales, and the binary fits' (lml, n_iter, nb) (m x 3 f64).

THE SETTINGS (`settings`, lane w723): every construct value but the kernel, as the params text
(core/archive_params_text.mojo), so a loaded model fitted again fits as the saved one would (optimizer=None keeps its
kernel, alpha is the one given, not the one a retry used). A regressor also holds `y_train` and `nb`, and, when its
kernel was optimized, `optimizer_theta`, `optimizer_values` and `optimizer_runs`.

A FILE WITHOUT A MEMBER ITS STATE NEEDS IS REFUSED naming it (`archive_exact`): `settings`, and a regressor's `y_train`
and `nb`. A classifier's estimators_ item, made from words, holds `binary_item` in the settings' place. `targets` and
`bounds` go together, as the three optimizer members do: a file with only some of them is refused.

Cost: once per save or load: the blocks read in place, the small kernel vectors and the per-fit scalars copied once;
nothing per call or row.
"""
from std.memory import bitcast
from gaussian_process.gp_schema import gp_kernel_table_malformed, gp_spec_of_node, gp_target_values
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_fields import native_archive_field_index
from core.native_archive_reader import (
    NativeArchivePlan, native_archive_gpr_plan, native_archive_gpr_class, native_archive_gpc_plan,
    native_archive_gpc_tail, archive_f64, archive_i32, archive_i64, archive_held,
)
from core.native_archive_writer import (
    native_archive_gpr_members, native_archive_gpc_members, archive_f64_words, archive_i32_words, archive_i64_words,
    archive_add_named,
)
from core.native_archive_write import NativeArchiveMember, archive_string
from core.archive_params_text import archive_params_text_except, archive_put_params
from core.abi.abi_core import MemberPlan, MemberMatrix, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.member_families import MEMBER_FAMILY_GP
# lane w55-schema-tables (2026-12-13): the count and each estimator's family and kind from the index, nothing decoded
# (lane w622-untangle-hubs: from the directory, core/member_schema_directory_source.mojo: no list compiled here)
from core.member_schema_directory_source import schema_directory
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block, archive_view_member, archive_is_fast, archive_f64_at, archive_fitted,
    archive_c_refusal, archive_c_ancestry, archive_block_of, archive_block_f64, archive_block_f32,
    archive_mode_of_plan, archive_value_int, archive_value_bool, archive_word,
    archive_word_int, archive_saved_text, archive_classes_member, archive_load_classes,
)

comptime _B_X = MEMBER_BLOCK_FAMILY
comptime _B_Y = MEMBER_BLOCK_FAMILY + 1
comptime _B_L = MEMBER_BLOCK_FAMILY + 2
comptime _B_DUAL = MEMBER_BLOCK_FAMILY + 3
comptime _B_KPARAMS = MEMBER_BLOCK_FAMILY + 4
comptime _B_KSCALES = MEMBER_BLOCK_FAMILY + 5
comptime _B_THETA = MEMBER_BLOCK_FAMILY + 6
comptime _B_VALUES = MEMBER_BLOCK_FAMILY + 7
comptime _B_RUNS = MEMBER_BLOCK_FAMILY + 8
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
    var kind = gp_spec_of_node(code)
    if kind >= 0:
        return kind
    raise Error("ValueError: mojolearn: the model bytes hold a kernel node of code " + String(code)
        + ", which names no kernel")


def _spec_index(kind: Int) raises -> Int:
    """The schema estimator of the GP family's specification kind `kind` (one pass over the schema, once per load)."""
    var d = schema_directory()  # lane w622: once, before the pass (the pass reads its digits as before)
    for i in range(d.count):  # small-loop(the schema's estimators, once per load)
        if d.family_at(i) == MEMBER_FAMILY_GP and d.kind_at(i) == kind:
            return i
    raise Error("RuntimeError: mojolearn core: no GP kernel specification of kind " + String(kind))


def _add_free_values(mut file: List[NativeArchiveMember], record: MemberSchemaRecord, nodes: Int,
                     count_scales: Int) raises:
    """Which hyperparameters of the kernel are free, and their bounds (module note THE SAVED KERNEL): `targets` <i4 (N,)
    and `bounds` <f8 (2 F,), from the state's NEW words. A kernel with none free writes neither. Once per save."""
    var bound_words = archive_word_int(record, 11)
    if bound_words < 1:
        return
    var bounds = List[Float64](capacity=bound_words)
    for i in range(bound_words):  # small-loop(the free values' bounds, once per save)
        bounds.append(archive_word(record, _HEADER + 4 * nodes + count_scales + i))
    archive_add_named(file, archive_i32_words(String("targets"),
                                              _table_ints(record, _HEADER + 3 * nodes + count_scales, nodes)))
    archive_add_named(file, archive_f64_words(String("bounds"), bounds))


def _saved_free_values(members: List[NativeArchiveDecoded], lengths: List[Int], mut targets: List[Int],
                       mut bounds: List[Float64]) raises:
    """`_add_free_values`' members read back, checked as a kernel's construction checks them; a file with neither is a
    kernel with no free value, one with only one of them is refused. Once per load."""
    var n = len(lengths)
    if native_archive_field_index(members, "targets") < 0:
        if native_archive_field_index(members, "bounds") >= 0:
            raise Error("ValueError: mojolearn: the model bytes carry a malformed kernel spec")
        targets.resize(n, 0)
        return
    var at = archive_held(members, "targets", "<i4", n)
    var free = 0
    for i in range(n):  # small-loop(the kernel's nodes, once per load)
        var target = archive_i32(members[at], i)
        var values = gp_target_values(target, lengths[i])
        if values < 0:
            raise Error("ValueError: mojolearn: the model bytes carry a malformed kernel spec")
        free += values
        targets.append(target)
    var held = archive_held(members, "bounds", "<f8", 2 * free)
    for i in range(free):  # small-loop(the free values, once per load)
        var low = archive_f64(members[held], 2 * i)
        var high = archive_f64(members[held], 2 * i + 1)
        if not (low - low == 0.0 and high - high == 0.0 and 0.0 < low and low <= high):
            raise Error("ValueError: every GP kernel bound must be finite and positive with low <= high")
        bounds.append(low)
        bounds.append(high)


def _spec_words(kinds: List[Int], params: List[Float64], lengths: List[Int], scales: List[Float64],
                count_scales: Int, targets: List[Int], bounds: List[Float64]) raises -> List[Float64]:
    """The canonical words of the saved kernel: root spec kind, N, S, F, B, kinds, parameters, lengths, the S length
    scales, the N targets, the B bounds (core/gp_schema.mojo THE KERNEL SPECIFICATIONS). A table that is no kernel's is
    refused here, before a state is made of it."""
    var n = len(kinds)
    if n < 1 or gp_kernel_table_malformed(kinds, params, lengths, scales, targets):
        raise Error("ValueError: mojolearn: the model bytes carry a malformed kernel spec")
    var words = List[Float64](capacity=5 + 4 * n + count_scales + len(bounds))
    words.append(Float64(_spec_kind(kinds[n - 1])))
    words.append(Float64(n))
    words.append(Float64(count_scales))
    words.append(Float64(len(bounds) // 2))
    words.append(Float64(len(bounds)))
    for i in range(n):  # small-loop(the kernel's nodes, once per load)
        words.append(Float64(kinds[i]))
    for i in range(n):  # small-loop(the kernel's nodes)
        words.append(params[i])
    for i in range(n):  # small-loop(the kernel's nodes)
        words.append(Float64(lengths[i]))
    for j in range(count_scales):  # small-loop(the kernel's length scales)
        words.append(scales[j])
    for i in range(n):  # small-loop(the kernel's nodes)
        words.append(Float64(targets[i]))
    for i in range(len(bounds)):  # small-loop(the free values' bounds)
        words.append(bounds[i])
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
        values.append(Float64(src[unsafe_offset=i]))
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
    _add_free_values(admitted, record, nodes, count_scales)
    archive_add_named(admitted, archive_string(String("settings"),
                                               archive_params_text_except(record, False, String("kernel"))))
    var y = archive_block(plan, state, _B_Y, est)
    archive_add_named(admitted, archive_view_member(String("y_train"), y, [n, outputs]))
    archive_add_named(admitted, archive_i64_words(String("nb"), [Int(archive_f64_at(s, 4, est))]))
    if archive_f64_at(s, 12, est) != 0.0:
        # the optimizer's record: theta and the free values <f8 (F,), its runs <f8 (runs, 4)
        var theta = archive_block(plan, state, _B_THETA, est)
        var values = archive_block(plan, state, _B_VALUES, est)
        var runs = archive_block(plan, state, _B_RUNS, est)
        archive_add_named(admitted, archive_view_member(String("optimizer_theta"), theta, [theta.cols]))
        archive_add_named(admitted, archive_view_member(String("optimizer_values"), values, [values.cols]))
        archive_add_named(admitted, archive_view_member(String("optimizer_runs"), runs, [runs.rows, 4]))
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
    var targets = List[Int](capacity=nodes)
    var bounds = List[Float64]()
    _saved_free_values(members, lengths, targets, bounds)
    load.spec_words = _spec_words(kinds, params, lengths, scales, count_scales, targets, bounds)
    var normalize = plan.ints[2] != 0
    archive_put_params(load, archive_saved_text(members, String("settings")))
    var nb = archive_i64(members[archive_held(members, "nb", "<i8", 1)], 0)
    var free = len(bounds) // 2
    var runs = -1  # the optimizer's runs; -1: the kernel was used as given
    var runs_at = native_archive_field_index(members, "optimizer_runs")
    if runs_at >= 0:
        runs = members[runs_at].layout.count // 4
    elif (native_archive_field_index(members, "optimizer_theta") >= 0
          or native_archive_field_index(members, "optimizer_values") >= 0):
        raise Error("ValueError: mojolearn: the model bytes hold a part of a GaussianProcessRegressor's optimizer "
            + "record without its runs")
    var scalars: List[Float64] = [
        0.0, Float64(n), Float64(d), Float64(plan.ints[1]), Float64(nb), 0.0, 0.0, plan.reals[3], plan.reals[1],
        plan.reals[2], 1.0 if normalize else 0.0, plan.reals[0], 1.0 if runs >= 0 else 0.0,
        Float64(free) if runs >= 0 else 0.0, Float64(max(runs, 0)), Float64(nodes),
    ]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))  # first: the scalars clear the state
    load.block(archive_block_of(_B_X, members[b[0]], n, d))
    load.block(archive_block_of(_B_L, members[b[1]], n, n))
    var outputs = members[b[2]].layout.count // n  # alpha is (n,) or (n, T): the plan checked it
    load.block(archive_block_of(_B_Y, members[archive_held(members, "y_train", "<f4", n * outputs)], n, outputs))
    if runs >= 0:
        load.block(archive_block_of(_B_THETA, members[archive_held(members, "optimizer_theta", "<f8", free)], 1, free))
        load.block(archive_block_of(_B_VALUES, members[archive_held(members, "optimizer_values", "<f8", free)], 1,
                                    free))
        load.block(archive_block_of(_B_RUNS, members[archive_held(members, "optimizer_runs", "<f8", 4 * runs)], runs,
                                    4))
    load.block(archive_block_of(_B_DUAL, members[b[2]], n, outputs))
    if outputs > 1:
        load.block(archive_block_of(_B_STATS, members[b[7]], 2, outputs))
    load.block(archive_block_f32(_B_KPARAMS, params, 1, nodes))
    load.block(archive_block_f32(_B_KSCALES, scales, 1, stored))  # last: MEMBER_IMPORT_DONE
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
    # multi_class='one_vs_one' (lane w849): L, pi, wsr and modes are vectors, the class pairs' own words end to end;
    # y holds -1 where a row is not of the pair
    var pairs = k > 2 and archive_word(record, 7) != 0.0
    var row_shape: List[Int] = [m, n]
    var factor_shape: List[Int] = [m, n * n]
    if pairs:
        row_shape = [pi.rows]
        factor_shape = [factor.rows]
    admitted.append(_flat_member(String("L"), factor, factor_shape^))
    if own.rows > 0:
        admitted.append(_flat_member(String("class_kernels"), own, [m, own.cols]))
    admitted.append(archive_classes_member(plan, record, state, String("classes")))
    admitted.append(archive_i32_words(String("kinds"), _table_ints(record, _HEADER, nodes)))
    admitted.append(_flat_member(String("kparams"), kp, [nodes]))
    admitted.append(archive_f64_words(String("lml"), lml))
    admitted.append(_flat_member(String("ls"), ks, [ks.rows * ks.cols]))
    admitted.append(archive_i32_words(String("ls_len"), _table_ints(record, _HEADER + 2 * nodes, nodes)))
    if modes.rows > 0:
        admitted.append(_flat_member(String("modes"), modes, row_shape.copy()))
    admitted.append(archive_i64_words(String("n_iter"), n_iter))
    admitted.append(archive_i64_words(String("nb"), nb))
    admitted.append(_flat_member(String("pi"), pi, row_shape.copy()))
    var item = archive_f64_at(s, 13, est) != 0.0  # an estimators_ item, made from words: its record names no setting
    if item and archive_word(record, 2) != 0.0:
        admitted.append(archive_i64_words(String("warm_start"), [1]))  # <i8 [1]; absent: False
    admitted.append(_flat_member(String("wsr"), wsr, row_shape^))
    admitted.append(archive_view_member(String("x"), x, [n, d]))
    admitted.append(_flat_member(String("y"), y, [m, n]))
    _add_free_values(admitted, record, nodes, count_scales)
    if item:
        archive_add_named(admitted, archive_i64_words(String("binary_item"), [1]))  # it answers nb_
    else:
        archive_add_named(admitted, archive_string(String("settings"),
                                                   archive_params_text_except(record, False, String("kernel"))))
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
    var targets = List[Int](capacity=nodes)
    var bounds = List[Float64]()
    _saved_free_values(members, lengths, targets, bounds)
    load.spec_words = _spec_words(kinds, params, lengths, scales, count_scales, targets, bounds)
    if native_archive_field_index(members, "binary_item") < 0:
        archive_put_params(load, archive_saved_text(members, String("settings")))
    else:
        # an estimators_ item, made from words: its record names no setting
        load.put(String("max_iter_predict"), archive_value_int(max_iter))
        if native_archive_field_index(members, "warm_start") >= 0:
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
    scalars[13] = 1.0 if native_archive_field_index(members, "binary_item") >= 0 else 0.0
    scalars[15] = Float64(nodes)
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))  # first: the scalars lay the state out
    load.block(archive_block_of(_B_X, members[b[4]], n, d))
    load.block(archive_block_of(_B_Y, members[b[6]], m, n))
    if len(members[b[7]].layout.shape) == 1:  # the class pairs' words (lane w849)
        load.block(archive_block_of(_B_L, members[b[7]], members[b[7]].layout.count, 1))
        load.block(archive_block_of(_B_PI, members[b[8]], members[b[8]].layout.count, 1))
        load.block(archive_block_of(_B_WSR, members[b[9]], members[b[9]].layout.count, 1))
    else:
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
        var words = members[b[8]].layout.count  # as many as pi: m x n, or the class pairs' rows
        load.block(archive_block_of(_B_MODES, members[archive_held(members, "modes", "<f4", words)], words, 1))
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
        dst[unsafe_offset=i] = bitcast[DType.uint64](words[i])
    return bytes^
