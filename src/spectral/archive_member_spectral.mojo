# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL FILE OF SpectralClustering (split unchanged out of cluster/archive_member_cluster.mojo by lane w1083,
2026-12-28, whose note says how a format's save and load are written): `mojolearn-spectral-1`. Read by the spectral unit
only (spectral/archive_unit_spectral.mojo). Once per save or load, nothing per row."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import NativeArchivePlan, archive_f64, archive_sized, native_archive_spectral_plan
from core.native_archive_writer import native_archive_spectral_members, archive_add_named
from core.native_archive_fields import native_archive_field_index  # (lane w709) eigen_solver
from core.native_archive_write import NativeArchiveMember, archive_string
from core.abi.abi_core import MemberPlan, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY
from core.member_dtypes import MEMBER_F32
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block, archive_view_member, archive_named_value, archive_word,
    archive_word_int, archive_word_bits, archive_is_fast, archive_f64_at, archive_fitted, archive_c_refusal,
    archive_c_ancestry, archive_saved_text, archive_block_of, archive_block_f64, archive_mode_of_plan,
    archive_value_int, archive_value_float, archive_value_text, archive_value_bool, archive_value_none, archive_f64_scalar,
)
from cluster.archive_member_words import archive_given_text, archive_names_of, archive_one_table


# ---- SpectralClustering (`mojolearn-spectral-1`; bindings/mojolearn/_spectral_impl.py) ----
#
# The member (spectral/spectral_member.mojo, kind 0): NEW words [1] n_clusters, [2] n_components (resolved), [3]
# n_init, [4] n_neighbors, [5] eigen_tol, [6] the seed's int64 bits, [8] affinity code, [9] prediction_data;
# blocks FAMILY labels int32 1 x n, + 1 the embedding, + 2 eigenvalues float32 1 x k, + 3 eigenvectors n x k, + 4
# the degree diagonal 1 x n, + 5 centroids clusters x k, + 6 the training rows n x features (0 x features without),
# SCALARS float64 [n_components_, n_iter_assign_].

def archive_save_spectral(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    if archive_word(record, 9) == 0.0:
        raise Error("ValueError: mojolearn SpectralClustering.save: prediction data was not stored; fit with "
            + "SpectralClustering(prediction_data=True). A model without it can label no new row, so there is "
            + "nothing a saved file could serve")
    var est = record.name.copy()
    var affinity = archive_given_text(record, String("affinity"))
    var labels = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var values = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 2, est)
    var vectors = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 3, est)
    var diag = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 4, est)
    var centroids = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 5, est)
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var n = diag.rows * diag.cols
    var k = values.rows * values.cols
    # 'rbf' (code 2) or another kernel's name (codes from 4: core/schema/spectral.json)
    var kernel = affinity == "rbf" or archive_word_int(record, 8) >= 4
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_string(String("affinity"), affinity))
    admitted.append(archive_view_member(String("centroids"), centroids, [centroids.rows, centroids.cols]))
    admitted.append(archive_view_member(String("diag"), diag, [n]))
    admitted.append(archive_view_member(String("eigenvalues"), values, [k]))
    admitted.append(archive_view_member(String("eigenvectors"), vectors, [vectors.rows, vectors.cols]))
    if kernel:  # (lane w1087: what the affinity of new rows is made with; in name order)
        admitted.append(archive_f64_scalar(String("gamma"), archive_word(record, 10)))
    admitted.append(archive_view_member(String("labels"), labels, [labels.rows * labels.cols]))
    var nf = 0
    if kernel or affinity == "nearest_neighbors":
        var x = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 6, est)
        nf = x.cols
        admitted.append(archive_view_member(String("x"), x, [x.rows, x.cols]))
    var seed_none = archive_named_value(record, String("random_state")).kind == SCHEMA_VALUE_NONE
    var meta: List[Int] = [archive_word_int(record, 1), Int(archive_f64_at(scalars, 0, est)), archive_word_int(record, 4),
                           archive_word_int(record, 3), archive_word_bits(record, 6), 1 if seed_none else 0, n, nf]
    if kernel and affinity != "rbf":
        # (lane w1289) the polynomial's degree, and its and the sigmoid's coef0: optional members, as eigen_solver
        archive_add_named(admitted, archive_f64_scalar(String("coef0"), archive_word(record, 14)))
        archive_add_named(admitted, archive_f64_scalar(String("degree"), archive_word(record, 13)))
    if archive_named_value(record, String("eigen_solver")).kind == SCHEMA_VALUE_TEXT:
        # lane w709: eigen_solver, an optional member: a file without it (None, or written before it) loads as None, so
        # the format keeps its version
        archive_add_named(admitted, archive_string(String("eigen_solver"),
                                                   archive_given_text(record, String("eigen_solver"))))
    return native_archive_spectral_members(admitted^, est, archive_is_fast(plan), archive_word(record, 5), meta)


def archive_load_spectral(members: List[NativeArchiveDecoded], index: Int) raises -> ArchiveLoad:
    var affinities = archive_names_of(index, String("affinity"))
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_spectral_plan(members, False, 0, affinities, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, archive_one_table(affinities^)))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    ref w = plan.ints
    var clusters = w[0]
    var k = w[1]
    var n = w[6]
    var nf = w[7]
    load.put(String("n_clusters"), archive_value_int(clusters))
    load.put(String("n_components"), archive_value_int(k))
    load.put(String("n_neighbors"), archive_value_int(w[2]))
    load.put(String("n_init"), archive_value_int(w[3]))
    load.put(String("random_state"), archive_value_none() if w[5] != 0 else archive_value_int(w[4]))
    load.put(String("eigen_tol"), archive_value_float(plan.reals[0]))
    var affinity = archive_saved_text(members, String("affinity"))
    load.put(String("affinity"), archive_value_text(affinity))
    if affinity != "nearest_neighbors" and affinity != "precomputed" and affinity != "precomputed_nearest_neighbors":
        load.put(String("gamma"), archive_value_float(plan.reals[1]))
        if affinity != "rbf":  # (the estimator's own admission refuses a value out of range, as at a construction)
            load.put(String("coef0"), archive_value_float(archive_f64(members[archive_sized(
                members, "coef0", "<f8", 1, "mojolearn: model file field 'coef0' must hold one value")], 0)))
            load.put(String("degree"), archive_value_float(archive_f64(members[archive_sized(
                members, "degree", "<f8", 1, "mojolearn: model file field 'degree' must hold one value")], 0)))
    load.put(String("prediction_data"), archive_value_bool(True))
    if native_archive_field_index(members, "eigen_solver") >= 0:
        load.put(String("eigen_solver"), archive_value_text(archive_saved_text(members, String("eigen_solver"))))
    # THE TRAINING BLOCK FIRST (lane AUDIT-P3-S1; spectral/spectral_member.mojo `_import`: "the training block comes
    # first (it sets rows and features)"; the eigenvectors and the degree diagonal are sized by its rows), in the
    # order the Python package's own import of a loaded model makes (bindings/member_spectral_boundary_door.mojo
    # :612-621): the saved rows ('nearest_neighbors', and 'rbf' since lane w1087), or an n x 0 block that carries n only
    if plan.blocks[5] >= 0:
        load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 6, members[plan.blocks[5]], n, nf))
    else:
        # 'precomputed' and 'precomputed_nearest_neighbors': a predict is given the affinity, or the distances, to the
        # training rows, so none are saved
        load.block(ArchiveBlock(MEMBER_BLOCK_FAMILY + 6, 0, n, 0, MEMBER_F32))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 2, members[plan.blocks[0]], 1, k))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 3, members[plan.blocks[1]], n, k))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 4, members[plan.blocks[2]], 1, n))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 5, members[plan.blocks[3]], clusters, k))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.blocks[4]], 1, n))
    var scalars: List[Float64] = [Float64(k), -1.0]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    # SpectralClustering.load (bindings/host_archive_native_door.mojo:1164-1220) sets no embedding_ (the file holds
    # the prediction data, not the embedding) and n_features_in_ only with the saved training rows
    # (affinity='nearest_neighbors', :1210-1212; 'rbf'): refused in Python's words, never an empty block or 0
    load.not_held(String("embedding_"))
    if affinity != "nearest_neighbors":
        load.not_held(String("affinity_matrix_"))  # (n x n words, which predict does not read: lane w1087)
    if plan.blocks[5] < 0:
        load.not_held(String("n_features_in_"))
    load.fitted_shape(nf, 1, 0)
    return load^
