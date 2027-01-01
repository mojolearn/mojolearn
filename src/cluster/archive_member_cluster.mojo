# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL FILES OF KMeans AND GaussianMixture (lane P3-S1 SAVE-LOAD; docs/plans/C_LIBRARY_PASS3_SPEC.md section 6):
per format, SAVE (a fitted state -> the writer's typed words and members: core/native_archive_writer.mojo
`native_archive_<format>_members`, the body Python's save calls) and LOAD (the reader's plan:
core/native_archive_reader.mojo `native_archive_<format>_plan`, the body Python's load calls -> the named values,
the blocks to import, the fitted shape: core/archive_member_common.mojo `ArchiveLoad`). One format, one reader, one
writer: a file either side writes, the other reads.

Formats here: mojolearn-kmeans-1 (KMeans), mojolearn-gmm-1 (GaussianMixture): the cluster unit's. The density unit's are
in dbscan/archive_member_density.mojo and the spectral unit's in spectral/archive_member_spectral.mojo (lane w1083, so an
edit of one family's file rebuilds that family's unit).

Each save reads the state's exported blocks in place and its NEW words (core/member_schema_state.mojo `words`),
each load the reader's plan; nothing per row. Once per save or load.
"""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    native_archive_kmeans_plan, NativeArchivePlan, ARCHIVE_KMEANS_CENTERS, ARCHIVE_KMEANS_LABELS,
    native_archive_mixture_plan,
)
from core.native_archive_writer import (
    native_archive_kmeans_members, native_archive_gmm_members, archive_add_named, archive_f64_words,
)
from core.native_archive_reader import archive_f64  # (lane w695) a KMeans file's init_centers
from core.member_schema_types import SchemaValue  # (lane w695) an array init put back as the init value
from core.member_lent import lent_len, lent_f64_ptr  # (lane w695) an array init's words read where they are
from core.native_archive_write import NativeArchiveMember, archive_string
from core.abi.abi_core import MemberPlan, MemberMatrix, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY
from core.member_families import MEMBER_FAMILY_MIXTURE
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_TEXT, SCHEMA_VALUE_INT, SCHEMA_VALUE_ARRAY
from core.checked_size import checked_mul
from core.archive_member_common import (
    ArchiveLoad, archive_block, archive_view_member, archive_named_value, archive_word,
    archive_word_int, archive_word_bits, archive_is_fast, archive_f64_at, archive_fitted, archive_enum_table,
    archive_c_refusal, archive_c_ancestry, archive_saved_text, archive_block_of, archive_block_f64,
    archive_mode_of_plan, archive_value_int, archive_value_float, archive_value_text, archive_value_none,
)
from cluster.archive_member_words import archive_saved_names, archive_no_tables, archive_given_text


# ---- KMeans (`mojolearn-kmeans-1`; bindings/mojolearn/cluster.py `_native_archive_bridge.register(KMeans, ...)`) ----
#
# The member (core/kmeans_member.mojo): NEW words [0] n_clusters, [1] init code, [2] n_init, [3] max_iter, [4] tol,
# [5] random_state's int64 bits, [6] metric code, [7] oversampling_factor; blocks FAMILY centers float32 k x d,
# SCALARS float64 [inertia, n_iter, sum_scale, weight_scale], FAMILY + 1 labels int32 1 x n.
# The file: centers <f4 (k, d), init / metric texts, labels <i4 (n,), meta <i8 [k, d, n, n_iter_, metric code, init
# code, max_iter, n_init, random_state], reals <f8 [inertia_, sum_scale_, weight_scale_, tol, oversampling_factor].

comptime _KMEANS_LABELS = MEMBER_BLOCK_FAMILY + 1
comptime _KMEANS_INIT_SAVED: StaticString = "k-means++,random,array"   # cluster.py _INIT_SAVED by code
comptime _KMEANS_METRIC_SAVED: StaticString = "euclidean,l2_sqrt_expanded"  # cluster.py _METRIC_SAVED by code


def _kmeans_text(record: MemberSchemaRecord, name: String, codes: List[String], array_name: String) raises -> String:
    """KMeans' saved metric / init text (the save schema's `choice` step): the str given as given, an int code by its
    saved name; an init given as an array is 'array' (the step's fallback)."""
    var value = archive_named_value(record, name)
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.copy()
    if value.kind == SCHEMA_VALUE_ARRAY and array_name.byte_length() > 0:
        return array_name.copy()
    if value.kind == SCHEMA_VALUE_INT and Int(value.integer) >= 0 and Int(value.integer) < len(codes):
        return codes[Int(value.integer)].copy()
    if value.kind == SCHEMA_VALUE_INT:
        raise Error("ValueError: mojolearn KMeans.save: " + name + " code " + String(Int(value.integer))
            + " is not one of " + String(len(codes)) + " saved codes")
    raise Error("ValueError: mojolearn KMeans.save: " + name + " holds a value whose saved name the format does "
        + "not give")


def archive_save_kmeans(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """KMeans.save's members (the writer's order and words) from a fitted C state."""
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var metric = _kmeans_text(record, String("metric"), archive_saved_names(_KMEANS_METRIC_SAVED), String(""))
    var init = _kmeans_text(record, String("init"), archive_saved_names(_KMEANS_INIT_SAVED), String("array"))
    var centers = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var labels = archive_block(plan, state, _KMEANS_LABELS, est)
    var n = labels.rows * labels.cols if labels.given() else 0
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_view_member(String("centers"), centers, [centers.rows, centers.cols]))
    admitted.append(archive_string(String("init"), init))
    # (lane w695) AN ARRAY INIT'S STARTING CENTERS: `init_centers` <f8 (n_clusters * n_features,), the init value as
    # given (float64 words, exact), so a loaded model's init is that array, as scikit-learn's pickle keeps it. The init
    # spelling 'array' was removed with init_centroids (61aeee0b37: an array given AS init is the one form); the file
    # still names it 'array' (code 2) and its load refused that name, so every KMeans fitted with an array init failed
    # to load (the first verify run, local-units-r9: identity.kmeans-array, identity.x-cluster-kmeans-init). Name order:
    # after `init`. Once per save
    var init_value = archive_named_value(record, String("init"))
    if init_value.kind == SCHEMA_VALUE_ARRAY:
        var count = lent_len(init_value)
        var src = lent_f64_ptr(init_value)
        var words = List[Float64](capacity=count)
        for k in range(count):  # small-loop(the starting centers' words, once per save)
            words.append(src[unsafe_offset=k])
        _ = init_value.kind  # its words were read through `src` above: alive past the copy (AGENTS.md part 6)
        admitted.append(archive_f64_words(String("init_centers"), words))
    admitted.append(archive_view_member(String("labels"), labels, [n]))
    admitted.append(archive_string(String("metric"), metric))
    var meta: List[Int] = [
        centers.rows, centers.cols, n, Int(archive_f64_at(scalars, 1, est)), archive_word_int(record, 6),
        archive_word_int(record, 1), archive_word_int(record, 3), archive_word_int(record, 2),
        archive_word_bits(record, 5),
    ]
    var reals: List[Float64] = [
        archive_f64_at(scalars, 0, est), archive_f64_at(scalars, 2, est), archive_f64_at(scalars, 3, est),
        archive_word(record, 4), archive_word(record, 7),
    ]
    return native_archive_kmeans_members(admitted^, est, archive_is_fast(plan), meta, reals)


def archive_load_kmeans(members: List[NativeArchiveDecoded], index: Int) raises -> ArchiveLoad:
    """KMeans.load through C: the reader's checks in their order (its refusals' marks filled for a C caller), then
    the state's named values (KMeans.load sets n_clusters, init, n_init, max_iter, tol, random_state, metric,
    oversampling_factor, bindings/host_archive_native_door.mojo `host_archive_kmeans`) and blocks."""
    var metric_names = List[String]()
    var metric_codes = List[Int]()
    archive_enum_table(index, String("metric"), metric_names, metric_codes)
    var start_names = List[String]()
    var start_codes = List[Int]()
    archive_enum_table(index, String("init"), start_names, start_codes)
    # (lane w695) a file of an array init names it 'array', code 2 (`archive_save_kmeans`; the init union's array form
    # packs code 2): read with its `init_centers`, below
    var init_at = -1
    for i in range(len(members)):  # small-loop(the file's members, once per load)
        if members[i].name == "init_centers":
            init_at = i
    if init_at >= 0:
        start_names.append(String("array"))
        start_codes.append(2)
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_kmeans_plan(members, False, 0, metric_names, metric_codes, start_names, start_codes,
                                          archive_c_ancestry(members))
    except error:
        var tables = List[List[String]]()
        tables.append(metric_names.copy())
        tables.append(start_names.copy())
        raise Error(archive_c_refusal(String(error), members, tables))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    var k = plan.ints[0]
    var d = plan.ints[1]
    var n = plan.ints[2]
    load.put(String("n_clusters"), archive_value_int(k))
    if init_at >= 0:
        # (lane w695) the starting centers as the init value (float64 words of an n_clusters x n_features array)
        ref saved = members[init_at]
        if saved.layout.dtype != "<f8" or saved.layout.count != checked_mul(k, d, "KMeans init centers"):
            raise Error("ValueError: mojolearn: the model bytes hold init_centers that are not n_clusters x "
                + "n_features float64 words")
        var words = List[Float64](capacity=saved.layout.count)
        for i in range(saved.layout.count):  # small-loop(the saved starting centers, once per load)
            words.append(archive_f64(saved, i))
        load.put(String("init"), SchemaValue(SCHEMA_VALUE_ARRAY, words^, d, List[String]()))
    else:
        load.put(String("init"), archive_value_text(archive_saved_text(members, String("init"))))
    load.put(String("n_init"), archive_value_int(plan.ints[7]))
    load.put(String("max_iter"), archive_value_int(plan.ints[6]))
    load.put(String("tol"), archive_value_float(plan.reals[3]))
    load.put(String("random_state"), archive_value_int(plan.ints[8]))
    load.put(String("metric"), archive_value_text(archive_saved_text(members, String("metric"))))
    load.put(String("oversampling_factor"), archive_value_float(plan.reals[4]))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.blocks[ARCHIVE_KMEANS_CENTERS]], k, d))
    var scalars: List[Float64] = [plan.reals[0], Float64(plan.ints[3]), plan.reals[1], plan.reals[2]]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    if n > 0:
        load.block(archive_block_of(_KMEANS_LABELS, members[plan.blocks[ARCHIVE_KMEANS_LABELS]], 1, n))
    load.fitted_shape(d, 1, 0)
    return load^


# ---- GaussianMixture (`mojolearn-gmm-1`; `_typed_save_gmm`) ----
#
# The member (mixture/mixture_member.mojo): NEW words [0] n_components, [1] max_iter, [2] tol, [3] reg_covar, [4]
# random_state's int64 bits, [5] init_params; blocks FAMILY weights float32 1 x k, + 1 means k x d, + 2 covariances
# k x d*d, + 3 precision Cholesky factors k x d*d, + 4 log-determinants 1 x k, SCALARS float64 [n_iter, converged,
# lower_bound].

#: (lane w695) the member's lower_bounds_ block (mixture/mixture_member.mojo MIXTURE_LOWER_BOUNDS), named here as the
#: member's ABI word
comptime _GMM_LOWER_BOUNDS = MEMBER_BLOCK_FAMILY + 10


def _gmm_option_route(record: MemberSchemaRecord) raises -> Bool:
    """Whether a schema-form GaussianMixture's NEW words take the option route, by the member's own rule
    (mixture/mixture_member.mojo `_schema_settings`: covariance_type != 'full' (word 6), init_params 'k-means++' /
    'random_from_data' (word 5: 2 / 3), n_init != 1 (word 7), warm_start (word 8), or a start given (words 9, 12,
    15)). Only THE SCHEMA FORM, by the member's own test (`_schema_form`: 18 or more words and an init code >= 0); the
    door form (six words, or a -1 code and a name's bytes, whose byte words are no settings) never does (audit
    fix-classical: the lane's `< 16` read a door-form name's bytes as settings). Once per save."""
    if len(record.words) < 18 or archive_word(record, 5) < 0.0:
        return False
    var init = archive_word_int(record, 5)
    return (archive_word_int(record, 6) != 0 or init == 2 or init == 3 or archive_word_int(record, 7) != 1
            or archive_word(record, 8) != 0.0 or archive_word(record, 9) != 0.0 or archive_word(record, 12) != 0.0
            or archive_word(record, 15) != 0.0)


def archive_save_gmm(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    if plan.family != MEMBER_FAMILY_MIXTURE or _gmm_option_route(record):
        # lane fix-classical (smoke 2afcec3334: x-cluster-gmm-options "model field covariances of 18 values is a 1 x 2
        # block", .inits a round trip that changed the model): a schema-form state whose settings take THE OPTION
        # ROUTE (mixture/mixture_member.mojo `_schema_settings`: its blocks are the x_cluster kind-5 state's, in the
        # covariance type's shape) was written in the default fit's format, which it is not
        # audit fix-classical: the refusal names the configuration that saves (it named an internal file)
        raise Error("NotImplementedError: mojolearn GaussianMixture.save: the model file holds a fit of the default "
            + "options only; fit with covariance_type='full', init_params='kmeans' or 'random', n_init=1, "
            + "warm_start=False and no means_init / weights_init / precisions_init to save the model")
    var est = record.name.copy()
    var weights = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var means = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 1, est)
    var covariances = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 2, est)
    var precisions = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 3, est)
    var log_det = archive_block(plan, state, MEMBER_BLOCK_FAMILY + 4, est)
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var k = means.rows
    var d = means.cols
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_string(String("covariance_type"), archive_given_text(record, String("covariance_type"))))
    admitted.append(archive_view_member(String("covariances"), covariances, [k * d * d]))
    admitted.append(archive_string(String("init_params"), archive_given_text(record, String("init_params"))))
    admitted.append(archive_view_member(String("log_det_chol"), log_det, [k]))
    admitted.append(archive_view_member(String("means"), means, [k * d]))
    admitted.append(archive_view_member(String("precisions_cholesky"), precisions, [k * d * d]))
    admitted.append(archive_view_member(String("weights"), weights, [k]))
    var ints: List[Int] = [k, d, Int(archive_f64_at(scalars, 0, est)), 1 if archive_f64_at(scalars, 1, est) != 0.0 else 0,
                           archive_word_int(record, 1), archive_word_bits(record, 4)]
    var reals: List[Float64] = [archive_f64_at(scalars, 2, est), archive_word(record, 2), archive_word(record, 3)]
    var file = native_archive_gmm_members(admitted^, est, archive_is_fast(plan), ints, reals)
    # (lane w695) lower_bounds_ (mixture/mixture_member.mojo MIXTURE_LOWER_BOUNDS: the fit's bound of each EM
    # iteration), which core/schema/mixture.json says is "saved with the model" and the model file did not hold (the
    # state walk did): `lower_bounds` <f8 (n_iter_,), when the fit kept it. The first verify run (local-units-r9)
    # refused the four GaussianMixture round trips "(differs: -lower_bounds_)". OPTIONAL ON READ. Once per save
    var bounds = MemberMatrix()
    try:
        bounds = archive_block(plan, state, _GMM_LOWER_BOUNDS, est)
    except error:
        if not String(error).startswith("AttributeError:"):
            raise error^
    if bounds.given() and bounds.rows * bounds.cols > 0:
        archive_add_named(file, archive_view_member(String("lower_bounds"), bounds, [bounds.rows * bounds.cols]))
    return file^


def archive_load_gmm(members: List[NativeArchiveDecoded]) raises -> ArchiveLoad:
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_mixture_plan(members, False, 0, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, archive_no_tables()))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    var k = plan.ints[0]
    var d = plan.ints[1]
    load.put(String("n_components"), archive_value_int(k))
    load.put(String("covariance_type"), archive_value_text(archive_saved_text(members, String("covariance_type"))))
    load.put(String("tol"), archive_value_float(plan.reals[1]))
    load.put(String("reg_covar"), archive_value_float(plan.reals[2]))
    load.put(String("max_iter"), archive_value_int(plan.ints[4]))
    load.put(String("init_params"), archive_value_text(archive_saved_text(members, String("init_params"))))
    # (saved as -1 when it was None, which no given seed is: a loaded model said random_state=-1, and its next fit was
    # refused for it)
    load.put(String("random_state"), archive_value_none() if plan.ints[5] < 0 else archive_value_int(plan.ints[5]))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.blocks[0]], 1, k))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 1, members[plan.blocks[1]], k, d))
    var dd = checked_mul(d, d, "GaussianMixture covariance words")  # w463: the file's d, no wrapped product
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 2, members[plan.blocks[2]], k, dd))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 3, members[plan.blocks[3]], k, dd))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY + 4, members[plan.blocks[4]], 1, k))
    # (lane w695) lower_bounds_ when saved (`archive_save_gmm`): after the means block, which clears it on an import
    var bounds_at = -1
    for i in range(len(members)):  # small-loop(the file's members, once per load)
        if members[i].name == "lower_bounds":
            bounds_at = i
    if bounds_at >= 0:
        if members[bounds_at].layout.dtype != "<f8":
            raise Error("ValueError: mojolearn: the model bytes hold lower_bounds that is not float64 ('<f8')")
        load.block(archive_block_of(_GMM_LOWER_BOUNDS, members[bounds_at], 1, members[bounds_at].layout.count))
    var scalars: List[Float64] = [Float64(plan.ints[2]), Float64(plan.ints[3]), plan.reals[0]]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.fitted_shape(d, 1, 0)
    return load^
