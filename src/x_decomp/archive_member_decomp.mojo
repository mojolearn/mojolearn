# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL FILES OF THE DECOMPOSITION AND KERNEL MEMBERS (lane P3-S1 SAVE-LOAD; docs/plans/C_LIBRARY_PASS3_SPEC.md
section 6): per format, SAVE (a fitted C state -> the ONE writer Python's save calls,
core/native_archive_writer.mojo) and LOAD (the ONE reader Python's load calls, core/native_archive_reader.mojo ->
core/archive_member_common.mojo `ArchiveLoad`). Formats here:

  mojolearn-pca-1, mojolearn-tsvd-1       PCA, TruncatedSVD (core/decomposition_member.mojo)
  mojolearn-kernel-ridge-1                KernelRidge (kernel_methods/kernel_ridge_member.mojo)
  mojolearn-nystroem-1, -rbf-sampler-1    Nystroem, RBFSampler (kernel_methods/kernel_approx_member.mojo)

Once per save or load; nothing per row.
"""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    NativeArchivePlan, native_archive_decomposition_plan, native_archive_kernel_plan, ARCHIVE_DECOMP_COMPONENTS,
    ARCHIVE_DECOMP_SINGULAR, ARCHIVE_DECOMP_MEAN, ARCHIVE_DECOMP_VARIANCE, ARCHIVE_DECOMP_RATIO,
    archive_exact, archive_f64, archive_has,
)
from core.native_archive_writer import (
    native_archive_pca_members, native_archive_tsvd_members, native_archive_kernel_members, archive_add_named,
    archive_f64_words,
)
from core.native_archive_write import NativeArchiveMember, archive_string
from core.member_abi import MemberPlan, MemberMatrix, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_F32
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_INT, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_NUMBERS,
)
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block, archive_view_member, archive_named_value, archive_word,
    archive_is_fast, archive_f64_at, archive_fitted, archive_c_refusal, archive_c_ancestry, archive_saved_text,
    archive_block_of, archive_block_f64, archive_block_f32, archive_mode_of_plan, archive_value_int,
    archive_value_float, archive_value_bool, archive_value_text, archive_enum_table,
)


def _no_tables() -> List[List[String]]:
    return List[List[String]]()


def archive_param_spelling(record_index: Int, record: MemberSchemaRecord, name: String) raises -> String:
    """Parameter `name`'s text as the save writes it (`_typed_text`: the str field as held): the str given; an int
    code by its first spelling in the schema's table."""
    var value = archive_named_value(record, name)
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.copy()
    if value.kind == SCHEMA_VALUE_INT:
        return archive_code_spelling(record_index, name, Int(value.integer))
    raise Error("ValueError: mojolearn " + record.name + ".save: " + name + " holds a value whose saved text the "
        + "format does not give")


def archive_code_spelling(record_index: Int, name: String, code: Int) raises -> String:
    """The first spelling of parameter `name` whose code is `code` (the schema's table, Python's door's)."""
    var names = List[String]()
    var codes = List[Int]()
    archive_enum_table(record_index, name, names, codes)
    for k in range(len(names)):  # small-loop(a fixed name table)
        if codes[k] == code:
            return names[k].copy()
    raise Error("ValueError: mojolearn: the model bytes hold " + name + " code " + String(code)
        + ", which this library's table does not name")


# ---- PCA / TruncatedSVD (`mojolearn-pca-1` / `-tsvd-1`; bindings/archive_schema_native_door.mojo
# `_typed_save_decomposition`) ----
#
# The member: NEW words [5] whiten (PCA); blocks SCALARS float64 (PCA [noise_variance_, n_components_,
# n_features_in_, n_samples_]; TruncatedSVD [n_components_, n_features_in_]), FAMILY components float32 nc x nf,
# FAMILY + 1 mean (PCA) 1 x nf, FAMILY + 2 explained_variance_, + 3 explained_variance_ratio_, + 4 singular_values_,
# each float32 1 x nc.

comptime _DECOMP_COMPONENTS = MEMBER_BLOCK_FAMILY
comptime _DECOMP_MEAN = MEMBER_BLOCK_FAMILY + 1
comptime _DECOMP_VARIANCE = MEMBER_BLOCK_FAMILY + 2
comptime _DECOMP_RATIO = MEMBER_BLOCK_FAMILY + 3
comptime _DECOMP_SINGULAR = MEMBER_BLOCK_FAMILY + 4


def archive_save_decomposition(plan: MemberPlan, record: MemberSchemaRecord, state: Int,
                               pca: Bool) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var components = archive_block(plan, state, _DECOMP_COMPONENTS, est)
    var singular = archive_block(plan, state, _DECOMP_SINGULAR, est)
    var nc = components.rows
    var nf = components.cols
    var admitted = List[NativeArchiveMember]()
    if pca:
        var mean = archive_block(plan, state, _DECOMP_MEAN, est)
        var variance = archive_block(plan, state, _DECOMP_VARIANCE, est)
        var ratio = archive_block(plan, state, _DECOMP_RATIO, est)
        admitted.append(archive_view_member(String("components"), components, [nc, nf]))
        admitted.append(archive_view_member(String("explained_variance"), variance, [nc]))
        admitted.append(archive_view_member(String("explained_variance_ratio"), ratio, [nc]))
        admitted.append(archive_view_member(String("mean"), mean, [nf]))
        admitted.append(archive_view_member(String("singular_values"), singular, [nc]))
        admitted.append(archive_string(String("svd_solver"), archive_param_spelling(record.index, record,
                                                                                    String("svd_solver"))))
        var meta: List[Int] = [Int(archive_f64_at(scalars, 1, est)), Int(archive_f64_at(scalars, 2, est)),
                               Int(archive_f64_at(scalars, 3, est)), 1 if archive_word(record, 5) != 0.0 else 0]
        return native_archive_pca_members(admitted^, est, archive_is_fast(plan), archive_f64_at(scalars, 0, est), meta)
    admitted.append(archive_string(String("algorithm"), archive_param_spelling(record.index, record,
                                                                               String("algorithm"))))
    admitted.append(archive_view_member(String("components"), components, [nc, nf]))
    admitted.append(archive_view_member(String("singular_values"), singular, [nc]))
    var meta: List[Int] = [Int(archive_f64_at(scalars, 0, est)), Int(archive_f64_at(scalars, 1, est))]
    return native_archive_tsvd_members(admitted^, est, archive_is_fast(plan), meta)


def archive_load_decomposition(members: List[NativeArchiveDecoded], pca: Bool) raises -> ArchiveLoad:
    """PCA.load / TruncatedSVD.load through C. A TruncatedSVD file holds no explained_variance_ /
    explained_variance_ratio_ (Python's loaded model has neither): their blocks are zero placeholders and the two
    attributes are refused in Python's words after the load (ArchiveLoad.not_held)."""
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_decomposition_plan(members, False, 0, pca, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    var nc = plan.ints[0]
    var nf = plan.ints[1]
    load.put(String("n_components"), archive_value_int(nc))
    if pca:
        load.put(String("whiten"), archive_value_bool(plan.ints[3] != 0))
        load.put(String("svd_solver"), archive_value_text(archive_saved_text(members, String("svd_solver"))))
        var scalars: List[Float64] = [plan.reals[0], Float64(nc), Float64(nf), Float64(plan.ints[2])]
        load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
        load.block(archive_block_of(_DECOMP_COMPONENTS, members[plan.blocks[ARCHIVE_DECOMP_COMPONENTS]], nc, nf))
        load.block(archive_block_of(_DECOMP_MEAN, members[plan.blocks[ARCHIVE_DECOMP_MEAN]], 1, nf))
        load.block(archive_block_of(_DECOMP_VARIANCE, members[plan.blocks[ARCHIVE_DECOMP_VARIANCE]], 1, nc))
        load.block(archive_block_of(_DECOMP_RATIO, members[plan.blocks[ARCHIVE_DECOMP_RATIO]], 1, nc))
        load.block(archive_block_of(_DECOMP_SINGULAR, members[plan.blocks[ARCHIVE_DECOMP_SINGULAR]], 1, nc))
        return load^
    load.put(String("algorithm"), archive_value_text(archive_saved_text(members, String("algorithm"))))
    var scalars: List[Float64] = [Float64(nc), Float64(nf)]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.block(archive_block_of(_DECOMP_COMPONENTS, members[plan.blocks[ARCHIVE_DECOMP_COMPONENTS]], nc, nf))
    # (lane AUDIT-P3-S1) the member's completion needs both variance blocks of the fitted size
    # (core/decomposition_member.mojo `_import` :1213-1216; the lane's EMPTY blocks were refused there): they are
    # imported as zero placeholders, which no transform reads, and the two attributes are refused after the load in
    # Python's words (TruncatedSVD.load sets neither: bindings/host_archive_native_door.mojo:186-189). No member
    # edit is needed (the lane's SHARED NEED 1 is withdrawn)
    var zeros = List[Float64](length=nc, fill=0.0)
    load.block(archive_block_f32(_DECOMP_VARIANCE, zeros, 1, nc))
    load.block(archive_block_f32(_DECOMP_RATIO, zeros, 1, nc))
    load.block(archive_block_of(_DECOMP_SINGULAR, members[plan.blocks[ARCHIVE_DECOMP_SINGULAR]], 1, nc))
    load.not_held(String("explained_variance_"))
    load.not_held(String("explained_variance_ratio_"))
    return load^


# ---- KernelRidge (`mojolearn-kernel-ridge-1`; bindings/mojolearn/kernel_methods.py, the save schema) ----
#
# The member: blocks SCALARS float64 [kernel, degree, gamma (resolved), coef0, alpha, rows, features, targets,
# info], FAMILY X_fit_ float32 rows x features, FAMILY + 1 dual_coef_ float32 rows x targets.
# The file: x_fit <f4 (n, d), dual <f4 (n * t,), hyper <f8 [gamma, coef0, alpha], meta <i8 [n, n_features_in_,
# n_targets_, kernel code, degree, info_, squeeze]; alphas <f8, only of a model whose alpha is an array.

#: The member that holds an array alpha
comptime _RIDGE_ALPHAS = "alphas"


def archive_save_kernel_ridge(plan: MemberPlan, record: MemberSchemaRecord,
                              state: Int) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var x_fit = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var dual = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 1, est)
    var n = Int(archive_f64_at(scalars, 5, est))
    var d = Int(archive_f64_at(scalars, 6, est))
    var t = Int(archive_f64_at(scalars, 7, est))
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_view_member(String("dual"), dual, [n * t]))
    admitted.append(archive_view_member(String("x_fit"), x_fit, [n, d]))
    var hyper: List[Float64] = [archive_f64_at(scalars, 2, est), archive_f64_at(scalars, 3, est),
                                archive_f64_at(scalars, 4, est)]
    # squeeze: a C caller's y is rows x targets; one target is written as Python's 1-D y (dual_coef_ (n,))
    var meta: List[Int] = [n, d, t, Int(archive_f64_at(scalars, 0, est)), Int(archive_f64_at(scalars, 1, est)),
                           Int(archive_f64_at(scalars, 8, est)), 1 if t == 1 else 0]
    var file = native_archive_kernel_members(admitted^, est, archive_is_fast(plan), 0, hyper, meta)
    var alpha = archive_named_value(record, String("alpha"))
    if len(alpha.numbers) > 0 and (alpha.kind == SCHEMA_VALUE_ARRAY or alpha.kind == SCHEMA_VALUE_NUMBERS):
        # one penalty a target, as given (hyper's alpha is then not the parameter)
        archive_add_named(file, archive_f64_words(String(_RIDGE_ALPHAS), alpha.numbers))
    return file^


def archive_load_kernel_ridge(members: List[NativeArchiveDecoded], index: Int) raises -> ArchiveLoad:
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_kernel_plan(members, False, 0, 0, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    var n = plan.ints[0]
    var d = plan.ints[1]
    var t = plan.ints[2]
    var kernel = plan.ints[3]
    var degree = plan.ints[4]
    load.put(String("kernel"), archive_value_text(archive_code_spelling(index, String("kernel"), kernel)))
    load.put(String("degree"), archive_value_int(degree))
    load.put(String("gamma"), archive_value_float(plan.reals[0]))
    load.put(String("coef0"), archive_value_float(plan.reals[1]))
    if archive_has(members, String(_RIDGE_ALPHAS)):
        var at = archive_exact(members, String(_RIDGE_ALPHAS), "<f8")
        var count = members[at].layout.count
        if count < 1:
            raise Error("ValueError: mojolearn: the model bytes hold an empty alpha array")
        var alphas = List[Float64](capacity=count)
        for c in range(count):  # small-loop(one penalty a target, once per load)
            alphas.append(archive_f64(members[at], c))
        load.put(String("alpha"), SchemaValue(SCHEMA_VALUE_ARRAY, alphas^, 0, List[String]()))
    else:
        load.put(String("alpha"), archive_value_float(plan.reals[2]))
    var scalars: List[Float64] = [Float64(kernel), Float64(degree), plan.reals[0], plan.reals[1], plan.reals[2],
                                  Float64(n), Float64(d), Float64(t), Float64(plan.ints[5])]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.blocks[0]], n, d))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 1, members[plan.blocks[1]], n, t))
    load.fitted_shape(d, t, 0)
    return load^


# ---- Nystroem / RBFSampler (`mojolearn-nystroem-1` / `-rbf-sampler-1`) ----
#
# The member: blocks SCALARS float64 [kind, kernel, degree, gamma (resolved), coef0, n_components (effective),
# features, sweeps, sigma, scale, seed low 32 bits, seed high 32 bits]; Nystroem FAMILY components_ q x d, + 1
# component_indices_ int32 1 x q, + 2 normalization_ q x q, + 3 eigenvalues_ 1 x q, + 4 eigenvectors_ q x q;
# RBFSampler FAMILY random_weights_ d x q, + 1 random_offset_ 1 x q.

#: Nystroem's kernel word of kernel='precomputed' (core/schema/kernel_approx.json)
comptime _NYSTROEM_PRECOMPUTED = 4


def _seed_of(scalars: MemberMatrix, est: String) raises -> Int:
    """random_state from its two 32-bit words (two's complement, `km_seed`'s)."""
    var low = Int(archive_f64_at(scalars, 10, est)) & 0xFFFFFFFF
    var high = Int(archive_f64_at(scalars, 11, est))
    return (high << 32) | low


def _seed_words(seed: Int) -> List[Float64]:
    var words: List[Float64] = [Float64(seed & 0xFFFFFFFF), Float64(seed >> 32)]
    return words^


def archive_save_kernel_approx(plan: MemberPlan, record: MemberSchemaRecord, state: Int,
                               nystroem: Bool) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var seed = _seed_of(scalars, est)
    var admitted = List[NativeArchiveMember]()
    if nystroem:
        var components = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
        var indices = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 1, est)
        var normalization = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 2, est)
        var eigenvalues = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 3, est)
        var eigenvectors = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 4, est)
        var q = components.rows
        var d = components.cols
        admitted.append(archive_view_member(String("component_indices"), indices, [q]))
        admitted.append(archive_view_member(String("components"), components, [q, d]))
        admitted.append(archive_view_member(String("eigenvalues"), eigenvalues, [q]))
        admitted.append(archive_view_member(String("eigenvectors"), eigenvectors, [q, q]))
        admitted.append(archive_view_member(String("normalization"), normalization, [q, q]))
        var hyper: List[Float64] = [archive_f64_at(scalars, 3, est), archive_f64_at(scalars, 4, est)]
        var meta: List[Int] = [q, d, Int(archive_f64_at(scalars, 1, est)), Int(archive_f64_at(scalars, 2, est)), seed,
                               Int(archive_f64_at(scalars, 7, est))]
        return native_archive_kernel_members(admitted^, est, archive_is_fast(plan), 1, hyper, meta)
    var weights = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var offset = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 1, est)
    var d = weights.rows
    var q = weights.cols
    admitted.append(archive_view_member(String("random_offset"), offset, [q]))
    admitted.append(archive_view_member(String("random_weights"), weights, [d, q]))
    var hyper: List[Float64] = [archive_f64_at(scalars, 3, est), archive_f64_at(scalars, 8, est),
                                archive_f64_at(scalars, 9, est)]
    var meta: List[Int] = [d, q, seed]
    return native_archive_kernel_members(admitted^, est, archive_is_fast(plan), 2, hyper, meta)


def archive_load_kernel_approx(members: List[NativeArchiveDecoded], index: Int, nystroem: Bool) raises -> ArchiveLoad:
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_kernel_plan(members, False, 0, 1 if nystroem else 2, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    var gamma = plan.reals[0]
    # (a Nystroem of a given kernel matrix takes no gamma, degree or coef0: named, they would refuse its next fit)
    var given = nystroem and plan.ints[2] == _NYSTROEM_PRECOMPUTED
    if not given:
        load.put(String("gamma"), archive_value_float(gamma))
    if nystroem:
        var q = plan.ints[0]
        var d = plan.ints[1]
        var kernel = plan.ints[2]
        var degree = plan.ints[3]
        var seed = plan.ints[4]
        load.put(String("kernel"), archive_value_text(archive_code_spelling(index, String("kernel"), kernel)))
        if not given:
            load.put(String("degree"), archive_value_int(degree))
            load.put(String("coef0"), archive_value_float(plan.reals[1]))
        load.put(String("n_components"), archive_value_int(q))
        load.put(String("random_state"), archive_value_int(seed))
        var words = _seed_words(seed)
        var scalars: List[Float64] = [0.0, Float64(kernel), Float64(degree), gamma, plan.reals[1], Float64(q),
                                      Float64(d), Float64(plan.ints[5]), 0.0, 0.0, words[0], words[1]]
        load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
        load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.blocks[0]], q, d))
        load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 1, members[plan.blocks[1]], 1, q))
        load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 2, members[plan.blocks[2]], q, q))
        load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 3, members[plan.blocks[3]], 1, q))
        load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 4, members[plan.blocks[4]], q, q))
        load.fitted_shape(d, q, 0)
        return load^
    var d = plan.ints[0]
    var q = plan.ints[1]
    var seed = plan.ints[2]
    load.put(String("n_components"), archive_value_int(q))
    load.put(String("random_state"), archive_value_int(seed))
    var words = _seed_words(seed)
    # kind 1 RBFSampler, kernel 2 (rbf), degree 0, coef0 0; sweeps 0
    var scalars: List[Float64] = [1.0, 2.0, 0.0, gamma, 0.0, Float64(q), Float64(d), 0.0, plan.reals[1], plan.reals[2],
                                  words[0], words[1]]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.blocks[0]], d, q))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 1, members[plan.blocks[1]], 1, q))
    load.fitted_shape(d, q, 0)
    return load^
