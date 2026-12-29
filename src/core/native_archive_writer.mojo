# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE saved-model writer (lane SAVE, wave 6): per format, the members a model
file holds, built from typed values. Python-free.

The reader (`core/native_archive_reader.mojo`) checks each format on load;
this file is the same formats on save: for each format ONE function
`native_archive_<format>_members` knows the member names, the dtype and word
order of every metadata vector, the format tag and its version, and returns
the members in the file's order (member names in byte order, the order the
old schema interpreter's writer sorted them into,
bindings/classical_archive_door.mojo `classical_archive_write`). Bytes and
framing stay `core/native_archive_write.mojo` (NPY headers, CRC, ZIP).

What crosses in: typed scalars (the vectors' words, the mode as fast or
identical) and `admitted`, the members whose bytes come from the caller's
objects (a fitted array's own buffer, a str parameter's code points, a class
table), unpacked by the adapter in name order (the old unpack order, so a
refusal there comes in the old order). No member is copied here: an admitted
member keeps the caller's buffer (pinned by the adapter until the write
returns); a vector is one owned list.

Every vector is the little-endian words the old interpreter stored
(bindings/archive_schema_native_door.mojo `_schema_put`): `<i8` the Int, `<f8`
the binary64, `<f4` one round-to-nearest of the binary64, `<i4` the Int after
the int32 range refusal. A constant text is `archive_string` (the `<U{n}`
code points `archive_unicode` wrote for the same Python str).
"""
from std.memory import bitcast
from core.native_archive_write import NativeArchiveMember, archive_owned, archive_string, archive_uint


# ---- shared member builders (the old interpreter's vector and text members) ----

def archive_i64_words(name: String, words: List[Int]) -> NativeArchiveMember:
    """An `i8` step's vector: one `<i8` word per item, shape (count,)."""
    var bytes = List[UInt8](capacity=len(words) * 8)
    for i in range(len(words)):  # small-loop(words): the fixed items of one saved metadata vector
        archive_uint(bytes, bitcast[DType.uint64](Int64(words[i])), 8)
    return archive_owned(name, "<i8", [len(words)], 8, bytes^)


def archive_f64_words(name: String, words: List[Float64]) -> NativeArchiveMember:
    """An `f8` step's vector: one `<f8` word per item, shape (count,)."""
    var bytes = List[UInt8](capacity=len(words) * 8)
    for i in range(len(words)):  # small-loop(words): the fixed items of one saved metadata vector
        archive_uint(bytes, bitcast[DType.uint64](words[i]), 8)
    return archive_owned(name, "<f8", [len(words)], 8, bytes^)


def archive_f32_words(name: String, words: List[Float64]) -> NativeArchiveMember:
    """An `f4` step's vector: each binary64 item rounded once to binary32
    (`Float32(...)`, the C cast `Array.from_list(..., "<f4")` made)."""
    var bytes = List[UInt8](capacity=len(words) * 4)
    for i in range(len(words)):  # small-loop(words): the fixed items of one saved metadata vector
        archive_uint(bytes, UInt64(bitcast[DType.uint32](Float32(words[i]))), 4)
    return archive_owned(name, "<f4", [len(words)], 4, bytes^)


def archive_i32_words(name: String, words: List[Int]) raises -> NativeArchiveMember:
    """An `i4` step's vector, refusing an item outside int32 with the old
    words (`_schema_put`)."""
    var bytes = List[UInt8](capacity=len(words) * 4)
    for i in range(len(words)):  # small-loop(words): the fixed items of one saved metadata vector
        if words[i] < -2147483648 or words[i] > 2147483647:
            raise Error("OverflowError: saved int32 field is out of range")
        archive_uint(bytes, UInt64(bitcast[DType.uint32](Int32(words[i]))), 4)
    return archive_owned(name, "<i4", [len(words)], 4, bytes^)


def archive_mode_member(fast: Bool) -> NativeArchiveMember:
    """The `numeric_mode` text of a `mode` step: the word `_schema_mode` folded
    and admitted (only fast or identical pass it)."""
    var word = String("identical")
    if fast:
        word = "fast"
    return archive_string("numeric_mode", word)


def archive_merge_named(var typed: List[NativeArchiveMember],
                        var admitted: List[NativeArchiveMember]) -> List[NativeArchiveMember]:
    """The members of two lists, each already in name order, in name order
    (String byte order, the old writer's `sort` of the member names; names
    are distinct within a file)."""
    var result = List[NativeArchiveMember](capacity=len(typed) + len(admitted))
    while len(typed) > 0 or len(admitted) > 0:  # small-loop(members): a format's fixed member list
        var take_typed = len(admitted) == 0
        if len(typed) > 0 and len(admitted) > 0:
            take_typed = typed[0].name < admitted[0].name
        if take_typed:
            result.append(typed.pop(0))
        else:
            result.append(admitted.pop(0))
    return result^


def archive_add_named(mut members: List[NativeArchiveMember], var member: NativeArchiveMember):
    """Place `member` into `members` (in name order) at its name's place: a
    merge of the one member with the list (the `pop(0)` / `append` form
    core/native_archive_standard.mojo compiles; no `List.insert` of a
    move-only member)."""
    var current = List[NativeArchiveMember]()
    swap(current, members)
    var one = List[NativeArchiveMember]()
    one.append(member^)
    members = archive_merge_named(one^, current^)


def archive_head_named(mut members: List[NativeArchiveMember], tag: String, estimator: String, fast: Bool):
    """The three members of a schema's `head()`: format, estimator and the
    numeric mode, each at its name's place."""
    archive_add_named(members, archive_string("format", tag))
    archive_add_named(members, archive_string("estimator", estimator))
    archive_add_named(members, archive_mode_member(fast))


# ---- coordinate descent (ElasticNet / Lasso save, `mojolearn-cd-1`; read by native_archive_cd_plan) ----

comptime ARCHIVE_CD_FORMAT = "mojolearn-cd-1"


def native_archive_cd_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                              intercept: Float64, alpha: Float64, l1_ratio: Float64, tol: Float64,
                              features: Int, fit_intercept: Bool, max_iter: Int,
                              n_iter: Int) -> List[NativeArchiveMember]:
    """`admitted` = [coef] (coef_ as held). File order: coef, estimator,
    format, hyper <f8 [alpha, l1_ratio, tol], intercept <f8 [intercept_],
    meta <i8 [n_features_in_, fit_intercept, max_iter, n_iter_],
    numeric_mode."""
    var typed = List[NativeArchiveMember]()
    typed.append(archive_string("estimator", estimator))
    typed.append(archive_string("format", ARCHIVE_CD_FORMAT))
    var hyper: List[Float64] = [alpha, l1_ratio, tol]
    typed.append(archive_f64_words("hyper", hyper))
    var one: List[Float64] = [intercept]
    typed.append(archive_f64_words("intercept", one))
    var meta: List[Int] = [features, 1 if fit_intercept else 0, max_iter, n_iter]
    typed.append(archive_i64_words("meta", meta))
    typed.append(archive_mode_member(fast))
    return archive_merge_named(typed^, admitted^)


# ---- forests (RandomForest* / DecisionTree* / ExtraTrees* save, `mojolearn-randomforest-1` /
# `mojolearn-extratrees-1`, each with its `-parallel-groves-1` form; read by native_archive_public_forest_plan) ----

comptime ARCHIVE_FOREST_RF_FORMAT = "mojolearn-randomforest-1"
comptime ARCHIVE_FOREST_ET_FORMAT = "mojolearn-extratrees-1"
comptime ARCHIVE_FOREST_GROVES_SUFFIX = "-parallel-groves-1"


def native_archive_forest_members(var admitted: List[NativeArchiveMember], estimator: String, extra: Bool,
                                  groves: Bool, meta: List[Int]) -> List[NativeArchiveMember]:
    """`admitted` in name order: classes (when the model holds classes_),
    colid, leaves, left_child, numeric_mode (a 'parallel_groves' model only),
    offsets, quesval. `extra`: the extra-trees tag, else the random forest's;
    `groves` adds the groves suffix to the tag (`forest_engine`). Typed:
    device "gpu" (the constant the format has always held), estimator,
    format, meta <i8 (three words, extra trees six)."""
    var typed = List[NativeArchiveMember]()
    typed.append(archive_string("device", "gpu"))
    typed.append(archive_string("estimator", estimator))
    var tag = String(ARCHIVE_FOREST_ET_FORMAT) if extra else String(ARCHIVE_FOREST_RF_FORMAT)
    if groves:
        tag += ARCHIVE_FOREST_GROVES_SUFFIX
    typed.append(archive_string("format", tag))
    typed.append(archive_i64_words("meta", meta))
    return archive_merge_named(typed^, admitted^)


# ---- decomposition (PCA / TruncatedSVD save, `mojolearn-pca-1` / `mojolearn-tsvd-1`; read by
# native_archive_decomposition_plan) ----

comptime ARCHIVE_PCA_FORMAT = "mojolearn-pca-1"
comptime ARCHIVE_TSVD_FORMAT = "mojolearn-tsvd-1"


def native_archive_pca_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                               noise_variance: Float64, meta: List[Int]) -> List[NativeArchiveMember]:
    """`admitted` in name order: components, explained_variance,
    explained_variance_ratio, mean, singular_values, svd_solver (text).
    Typed: head, noise_variance <f8 [noise_variance_], meta <i8
    [n_components_, n_features_in_, n_samples_, whiten]."""
    archive_head_named(admitted, ARCHIVE_PCA_FORMAT, estimator, fast)
    var noise: List[Float64] = [noise_variance]
    archive_add_named(admitted, archive_f64_words("noise_variance", noise))
    archive_add_named(admitted, archive_i64_words("meta", meta))
    return admitted^


def native_archive_kde_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                               bandwidth: Float64, meta: List[Int]) -> List[NativeArchiveMember]:
    """KernelDensity save (`mojolearn-kde-1`; read by native_archive_kde_plan).
    `admitted` in name order: kernel, metric (texts), weights (when the
    model holds sample weights), x. Typed: head, bandwidth <f8 [bandwidth],
    meta <i8 [n_features_in_, n_samples_fit_, weights held]."""
    archive_head_named(admitted, ARCHIVE_KDE_FORMAT, estimator, fast)
    var one: List[Float64] = [bandwidth]
    archive_add_named(admitted, archive_f64_words("bandwidth", one))
    archive_add_named(admitted, archive_i64_words("meta", meta))
    return admitted^


def native_archive_dbscan_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                                  eps: Float64, meta: List[Int]) -> List[NativeArchiveMember]:
    """DBSCAN save (`mojolearn-dbscan-1`; read by native_archive_dbscan_plan).
    `admitted` in name order: algorithm (text), components, core_labels,
    core_sample_indices, labels, metric (lower-cased text). Typed: head,
    eps <f8 [eps], meta <i8 [n_features_in_, n_samples_fit_, min_samples]."""
    archive_head_named(admitted, ARCHIVE_DBSCAN_FORMAT, estimator, fast)
    var one: List[Float64] = [eps]
    archive_add_named(admitted, archive_f64_words("eps", one))
    archive_add_named(admitted, archive_i64_words("meta", meta))
    return admitted^


def native_archive_gmm_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                               ints: List[Int], reals: List[Float64]) -> List[NativeArchiveMember]:
    """GaussianMixture save (`mojolearn-gmm-1`; read by
    native_archive_mixture_plan). `admitted` in name order: covariance_type
    (text), covariances (flat), init_params (text), log_det_chol, means
    (flat), precisions_cholesky (flat), weights. Typed: head, ints <i8
    [k, d, n_iter_, converged_, max_iter, random_state], reals <f8
    [lower_bound_, tol, reg_covar]."""
    archive_head_named(admitted, ARCHIVE_GMM_FORMAT, estimator, fast)
    archive_add_named(admitted, archive_i64_words("ints", ints))
    archive_add_named(admitted, archive_f64_words("reals", reals))
    return admitted^


def native_archive_logistic_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                                    meta: List[Int]) -> List[NativeArchiveMember]:
    """LogisticRegression save (`mojolearn-logistic-1`; read by
    native_archive_logistic_plan). `admitted`: classes (the class table), w.
    Typed: head, meta <i8 [n_features_in_, fit_intercept]."""
    archive_head_named(admitted, "mojolearn-logistic-1", estimator, fast)
    archive_add_named(admitted, archive_i64_words("meta", meta))
    return admitted^


def native_archive_spectral_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                                    eigen_tol: Float64, meta: List[Int]) -> List[NativeArchiveMember]:
    """SpectralClustering save (`mojolearn-spectral-1`; read by
    native_archive_spectral_plan). `admitted` in name order: affinity (text),
    centroids, diag, eigenvalues, eigenvectors, gamma (<f8 [gamma], affinity
    'rbf' only), labels, x (affinity 'nearest_neighbors' and 'rbf'). Typed: head, eigen_tol <f8 [_eigen_tol], meta
    <i8 [_n_clusters, n_components_, _n_neighbors, _n_init, _seed,
    random_state is None, len(diag), n_features_in_ or 0]."""
    archive_head_named(admitted, "mojolearn-spectral-1", estimator, fast)
    var one: List[Float64] = [eigen_tol]
    archive_add_named(admitted, archive_f64_words("eigen_tol", one))
    archive_add_named(admitted, archive_i64_words("meta", meta))
    return admitted^


# TOMBSTONE: RadiusNeighbors (merged into NearestNeighbors, plan P10) deleted 2026-12-20 by lane w520-s2: its writer
# `native_archive_radius_members` (`mojolearn-radius-1`) is recoverable at 064887f131; its reader was deleted by lane
# w728a (such a file is refused by its version, core/archive_words.mojo).
# Restore: experiments/removed/RadiusNeighbors.patch


def native_archive_embedding_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                                     meta: List[Int], options: List[Float64]) -> List[NativeArchiveMember]:
    """Embedding save (`mojolearn-embedding-1`; read by
    `native_archive_embedding_plan`). `admitted`: plan (text), weight. Typed: head, meta
    <i8 [num_embeddings, embedding_dim, padding_idx or -1], and, when
    `options` holds words, options <f8 [max_norm (0: None), norm_type,
    scale_grad_by_freq, sparse]: a layer with none of them writes the file it
    wrote before."""
    archive_head_named(admitted, "mojolearn-embedding-1", estimator, fast)
    archive_add_named(admitted, archive_i64_words("meta", meta))
    if len(options) > 0:
        archive_add_named(admitted, archive_f64_words("options", options))
    return admitted^


def native_archive_holtwinters_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                                       eps: Float64, meta: List[Int]) -> List[NativeArchiveMember]:
    """ExponentialSmoothing save (`mojolearn-holtwinters-1`; read by
    `native_archive_holtwinters_plan`). `admitted` in name order:
    alpha, beta, components, criterion, gamma, initialization_method (text),
    n_iter, seasonal (text), sse. Typed: head, eps <f8 [eps], meta <i8 [n,
    ts_num, seasonal_periods, start_periods]."""
    archive_head_named(admitted, "mojolearn-holtwinters-1", estimator, fast)
    archive_add_named(admitted, archive_i64_words("meta", meta))
    var one: List[Float64] = [eps]
    archive_add_named(admitted, archive_f64_words("eps", one))
    return admitted^


def native_archive_svr_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                               hyper: List[Float64], meta: List[Int],
                               kernel_params: List[Float64]) -> List[NativeArchiveMember]:
    """SVR save (`mojolearn-svr-1`; read by native_archive_svm_plan).
    `admitted` in name order: dual_coef, gamma (text), intercept, kernel
    (text), support, support_vectors. Typed: head, hyper <f8 [C, epsilon,
    tol, cache_size, gamma], meta <i8 [n_features_in_, n_support_, n_iter_,
    max_iter, nochange_steps], kernel_params <f8 [degree, coef0] (poly and
    sigmoid kernels only: empty `kernel_params` writes no member)."""
    archive_head_named(admitted, "mojolearn-svr-1", estimator, fast)
    archive_add_named(admitted, archive_f64_words("hyper", hyper))
    archive_add_named(admitted, archive_i64_words("meta", meta))
    if len(kernel_params):
        archive_add_named(admitted, archive_f64_words("kernel_params", kernel_params))
    return admitted^


def native_archive_hdbscan_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                                   ints: List[Int], reals: List[Float64]) -> List[NativeArchiveMember]:
    """HDBSCAN save (`mojolearn-hdbscan-4`; read by
    native_archive_hdbscan_plan). `admitted` in name order: centroids (when held), cluster_selection_method
    (text), core_distances, deaths, exemplar_idx, exemplar_label_offsets,
    index_into_children, labels, lambdas, medoids (when held), metric (text),
    minimum_spanning_tree <f8 (n - 1, 3; when held), parents, raw_data,
    selected_clusters. Typed: head, ints <i8 (thirteen words: n_features_in_,
    n_clusters_, n_outliers_, n_boruvka_rounds_, n_condensed_clusters_,
    n_edges, min_cluster_size, min_samples or -1, max_cluster_size,
    allow_single_cluster, n_exemplars, store_centers code, gen_min_span_tree),
    reals <f8 [alpha, cluster_selection_epsilon]."""
    archive_head_named(admitted, "mojolearn-hdbscan-4", estimator, fast)
    archive_add_named(admitted, archive_i64_words("ints", ints))
    archive_add_named(admitted, archive_f64_words("reals", reals))
    return admitted^


def native_archive_gbdt_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                                meta: List[Int], bias: Float64) -> List[NativeArchiveMember]:
    """GradientBoosting* save (`mojolearn-gbdt-1`; read by
    native_archive_public_gbdt_plan). `admitted`
    in name order: category_map (when held), feature_importances (when held),
    loss (text), model (the model text's UTF-8 bytes, `<u1`). Typed: head,
    meta <i8 [n_features_in_, approx_dim_, n_classes_ or -1,
    best_iteration_ or -1, stopped_early_], bias <f8 [bias_]."""
    archive_head_named(admitted, "mojolearn-gbdt-1", estimator, fast)
    archive_add_named(admitted, archive_i64_words("meta", meta))
    var one: List[Float64] = [bias]
    archive_add_named(admitted, archive_f64_words("bias", one))
    return admitted^


def native_archive_kmeans_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                                  meta: List[Int], reals: List[Float64]) -> List[NativeArchiveMember]:
    """KMeans save (`mojolearn-kmeans-1`; read by native_archive_kmeans_plan).
    `admitted` in name order: centers, init (text), labels, metric (text).
    Typed: head, meta <i8 [k, d, n, n_iter_, metric code, init code,
    max_iter, n_init, random_state], reals <f8 [inertia_, sum_scale_,
    weight_scale_, tol, oversampling_factor]."""
    archive_head_named(admitted, "mojolearn-kmeans-1", estimator, fast)
    archive_add_named(admitted, archive_i64_words("meta", meta))
    archive_add_named(admitted, archive_f64_words("reals", reals))
    return admitted^


def native_archive_agglomerative_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                                         meta: List[Int], tree: List[Int]) -> List[NativeArchiveMember]:
    """AgglomerativeClustering save (`mojolearn-agglomerative-1`; read by
    native_archive_agglomerative_plan). `admitted` in name order: labels,
    metric (text), x. Typed: head, meta <i8 [n_clusters_, n_features_in_,
    n_leaves_]. Lane w695b, THE MERGE TREE (optional members, as knn's radius: the reader takes a file without them
    as before): `admitted` may begin with children (<i4 merges x 2) and distances (<f4 merges), and `tree` (two
    words, or none) is written as merge_meta <i8 [n_boruvka_rounds_, n_connected_components_]."""
    archive_head_named(admitted, "mojolearn-agglomerative-1", estimator, fast)
    archive_add_named(admitted, archive_i64_words("meta", meta))
    if len(tree) > 0:
        archive_add_named(admitted, archive_i64_words("merge_meta", tree))
    return admitted^


def native_archive_knn_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                               p: Float64, meta: List[Int], radius: Float64) -> List[NativeArchiveMember]:
    """NearestNeighbors / KNeighborsClassifier / KNeighborsRegressor save
    (`mojolearn-knn-2`; read by native_archive_knn_plan). `admitted` in name
    order: algorithm (text), class_counts <i8 and classes (the classifier's
    labels, one output after the other: <i8, <f8 or a list of str), index,
    metric (text), weights (text: the parameter, or "uniform" when it is
    None), y_cols (outputs x n: the classifier's class codes <i4, the
    regressor's targets <f4). Typed: head, p <f8 [p], meta <i8 [n_features_in_,
    n_samples_fit_, n_neighbors, query_tile, outputs_2d_, y_cols rows or 1].
    `radius` (w520-s2, NearestNeighbors only: its radius_neighbors' default radius, which RadiusNeighbors' file kept
    before the merge, plan P10): radius <f8 [radius] when given (>= 0), which the reader requires of its file."""
    archive_head_named(admitted, "mojolearn-knn-2", estimator, fast)
    var one: List[Float64] = [p]
    archive_add_named(admitted, archive_f64_words("p", one))
    archive_add_named(admitted, archive_i64_words("meta", meta))
    if radius >= 0.0:
        var r: List[Float64] = [radius]
        archive_add_named(admitted, archive_f64_words("radius", r))
    return admitted^


def native_archive_arima_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                                 exog: Bool, meta: List[Int]) -> List[NativeArchiveMember]:
    """ARIMA save (`mojolearn-arima-1`, with exogenous regressors
    `mojolearn-arima-2`; read by native_archive_arima_plan). `admitted` in
    name order: aic, bic, exog (arima-2), fx, llf, method (text), n_iter,
    params, retcode, trend (lower-cased text), x, x0, y (the series as
    (batch, n_obs)). Typed: head, meta <i8 [order (3), seasonal_order (4), k_,
    batch_size_, n_obs_, maxiter, input_copied_] (+ n_exog_ for arima-2)."""
    var tag = String("mojolearn-arima-1")
    if exog:
        tag = "mojolearn-arima-2"
    archive_head_named(admitted, tag, estimator, fast)
    archive_add_named(admitted, archive_i64_words("meta", meta))
    return admitted^


def native_archive_umap_members(var admitted: List[NativeArchiveMember], estimator: String,
                                extras: List[Float64], meta: List[Int],
                                controls: List[Float64]) -> List[NativeArchiveMember]:
    """UMAP save (`mojolearn-umap-2`; read by native_archive_umap_plan).
    `admitted` in name order: embedding, graph <f8 (5, THE GRAPH RECORD, when
    held), graph_data <f4 / graph_indices <i4 / graph_indptr <i8 (a supplied
    graph's graph_, when held instead), graph_target <f4 (the record's target,
    when it has one), init (the init name, or "array"),
    metric (text), numeric_mode (the fit's mode text, as held), training.
    Typed: estimator, format, extras <f8 (config words 11-14), meta <i8
    (config words 0, 1, 2, 7, 10, n_epochs is None, input_copied_), controls
    <f4 (config words 3, 4, 5, 6, 8, 9)."""
    archive_add_named(admitted, archive_string("format", "mojolearn-umap-2"))
    archive_add_named(admitted, archive_string("estimator", estimator))
    archive_add_named(admitted, archive_f64_words("extras", extras))
    archive_add_named(admitted, archive_i64_words("meta", meta))
    archive_add_named(admitted, archive_f32_words("controls", controls))
    return admitted^


def native_archive_svc_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                               labels: List[Float64], hyper: List[Float64], meta: List[Int],
                               coef0: List[Float64], break_ties: List[Int]) -> List[NativeArchiveMember]:
    """SVC save (`mojolearn-svc-1`; read by native_archive_svm_plan /
    native_archive_svm_class / native_archive_svm_tail). `admitted` in name
    order: classes (when held), dual_coef, gamma (text), intercept, kernel
    (text), then for a one-vs-one model pair_b <f4, pair_dual <f4, pair_meta
    <i8, pair_support <i4, pair_sv <f4, then prob_ab <f8 (probability=True),
    shape (text, one-vs-one), support, support_vectors. Typed: head, labels
    <f8 [2] ([_label0, _label1] binary, [0, 1] one-vs-one), hyper <f8 [C,
    tol, cache_size, gamma], meta <i8 (six words), coef0 <f8 [coef0] (poly
    and sigmoid only: empty writes none), break_ties <i8 (one-vs-one only:
    empty writes none)."""
    archive_head_named(admitted, "mojolearn-svc-1", estimator, fast)
    archive_add_named(admitted, archive_f64_words("labels", labels))
    archive_add_named(admitted, archive_f64_words("hyper", hyper))
    archive_add_named(admitted, archive_i64_words("meta", meta))
    if len(coef0):
        archive_add_named(admitted, archive_f64_words("coef0", coef0))
    if len(break_ties):
        archive_add_named(admitted, archive_i64_words("break_ties", break_ties))
    return admitted^


def native_archive_iforest_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                                   ints: List[Int], reals: List[Float64],
                                   fit_rows: Int) -> List[NativeArchiveMember]:
    """IsolationForest save (`mojolearn-iforest-2`; read by
    native_archive_public_iforest_plan).
    `admitted` in name order: node_feature, node_left, node_right,
    node_threshold, tree_offsets (the fitted forest's five blocks). Typed:
    head, ints <i8 (eleven knob words), reals <f8 [max_samples_frac,
    max_features_frac, contamination, offset_]. Lane w695b: fit_rows <i8 [the fit's row count] when the state holds
    it (>= 1), an optional member as knn's radius (the reader takes a file without it as before): the loaded model
    regenerates estimators_samples_ / estimators_features_ from the seed over those rows."""
    archive_head_named(admitted, "mojolearn-iforest-2", estimator, fast)
    if fit_rows >= 1:
        var rows: List[Int] = [fit_rows]
        archive_add_named(admitted, archive_i64_words("fit_rows", rows))
    archive_add_named(admitted, archive_i64_words("ints", ints))
    archive_add_named(admitted, archive_f64_words("reals", reals))
    return admitted^


def native_archive_gpr_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                               ints: List[Int], reals: List[Float64]) -> List[NativeArchiveMember]:
    """GaussianProcessRegressor save (`mojolearn-gp-1`; read by
    native_archive_gpr_plan). `admitted` in name order: L (flat), X_train,
    alpha, kinds, ls, ls_len, params (the kernel's four node members). Typed:
    head, ints <i8 [n_features_in_, info_, normalize_y_, length-scale count],
    reals <f8 [_alpha, _y_train_mean, _y_train_std, log marginal likelihood]."""
    archive_head_named(admitted, "mojolearn-gp-1", estimator, fast)
    archive_add_named(admitted, archive_i64_words("ints", ints))
    archive_add_named(admitted, archive_f64_words("reals", reals))
    return admitted^


def native_archive_gpc_members(var admitted: List[NativeArchiveMember], fast: Bool,
                               meta: List[Int]) -> List[NativeArchiveMember]:
    """GaussianProcessClassifier save (`mojolearn.gpc.v1`; read by
    native_archive_gpc_plan / native_archive_gpc_tail). `admitted` in name
    order: L, classes, kinds, kparams, lml, ls, ls_len, n_iter, nb, pi, wsr,
    x, y (the kernel's node members, the class table, the stacked per-class
    fits). Typed: format, estimator (the constant class name the format
    names), numeric_mode, meta <i8 [n_train, n_features, n_estimators,
    max_iter_predict, length-scale count, n_classes]."""
    archive_head_named(admitted, "mojolearn.gpc.v1", "GaussianProcessClassifier", fast)
    archive_add_named(admitted, archive_i64_words("meta", meta))
    return admitted^


def native_archive_kernel_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                                  kind: Int, hyper: List[Float64], meta: List[Int]) -> List[NativeArchiveMember]:
    """KernelRidge (`kind` 0, `mojolearn-kernel-ridge-1`), Nystroem (1,
    `mojolearn-nystroem-1`), RBFSampler (2, `mojolearn-rbf-sampler-1`) save;
    read by native_archive_kernel_plan. `admitted` in name order: KernelRidge
    dual (flat), x_fit; Nystroem component_indices, components, eigenvalues,
    eigenvectors, normalization; RBFSampler random_offset, random_weights.
    Typed: head, hyper <f8 (KernelRidge three kernel parameters, Nystroem
    two, RBFSampler gamma, sigma_, scale_), meta <i8 (KernelRidge [n_fit,
    n_features_in_, n_targets_, kernel code, degree, info_, squeeze],
    Nystroem [n_components, n_features, kernel code, degree, word 4,
    sweeps_], RBFSampler [n_features, n_components, word 1])."""
    var tag = String("mojolearn-kernel-ridge-1")
    if kind == 1:
        tag = "mojolearn-nystroem-1"
    elif kind == 2:
        tag = "mojolearn-rbf-sampler-1"
    archive_head_named(admitted, tag, estimator, fast)
    archive_add_named(admitted, archive_f64_words("hyper", hyper))
    archive_add_named(admitted, archive_i64_words("meta", meta))
    return admitted^


def native_archive_ann_members(var admitted: List[NativeArchiveMember], tag: String, estimator: String,
                               fast: Bool, params: List[Int], fitted: List[Int]) -> List[NativeArchiveMember]:
    """IVFPQIndex (`mojolearn-ivf-pq-1`), CagraIndex (`mojolearn-cagra-2`),
    IVFSQIndex (`mojolearn-ivf-sq-1`), IVFRaBitQIndex (`mojolearn-ivf-rabitq-1`)
    save; read by native_archive_ann_plan. These formats are described by
    their class's tables (`_SAVE_FORMAT`, `_SAVE_PARAMS`, `_SAVE_FITTED`,
    `_SAVE_ARRAYS`, python/mojolearn/_ann_*.py), which the reader's layout
    (`host_archive_ann_layouts`) and the registered save steps both come
    from; `tag` is the class's `_SAVE_FORMAT`. `admitted` in name order: the
    class's saved arrays, each named without its trailing underscore, as
    held (IVFPQIndex's codes exported from the device index when only the
    device holds them). Typed: head, params <i8 (the `_SAVE_PARAMS` words),
    fitted <i8 (the `_SAVE_FITTED` words)."""
    archive_head_named(admitted, tag, estimator, fast)
    archive_add_named(admitted, archive_i64_words("params", params))
    archive_add_named(admitted, archive_i64_words("fitted", fitted))
    return admitted^


comptime ARCHIVE_IVF_FORMAT = "mojolearn-ivf-flat-1"


def native_archive_ivf_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                               meta: List[Int]) -> List[NativeArchiveMember]:
    """IVFIndex save (`mojolearn-ivf-flat-1`; read by native_archive_ivf_plan).
    `admitted` in name order: center_norms, centers, list_data (the list
    vectors, exported from the index's member state when only the device
    holds them), list_indices, list_offsets. Typed: head, meta <i8 [n_rows_,
    n_features_in_, n_lists_, metric_code_, n_probes, n_neighbors,
    kmeans_n_iters, random_state]."""
    archive_head_named(admitted, ARCHIVE_IVF_FORMAT, estimator, fast)
    archive_add_named(admitted, archive_i64_words("meta", meta))
    return admitted^


comptime ARCHIVE_KDE_FORMAT = "mojolearn-kde-1"
comptime ARCHIVE_DBSCAN_FORMAT = "mojolearn-dbscan-1"
comptime ARCHIVE_GMM_FORMAT = "mojolearn-gmm-1"


def native_archive_tsvd_members(var admitted: List[NativeArchiveMember], estimator: String, fast: Bool,
                                meta: List[Int]) -> List[NativeArchiveMember]:
    """`admitted` in name order: algorithm (text), components,
    singular_values. Typed: head, meta <i8 [n_components_, n_features_in_]."""
    archive_head_named(admitted, ARCHIVE_TSVD_FORMAT, estimator, fast)
    archive_add_named(admitted, archive_i64_words("meta", meta))
    return admitted^
