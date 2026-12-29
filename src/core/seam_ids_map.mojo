# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEAM IDS OF LANE UNTANGLE2-MAP (2026-12-09; its range 500-539, core/split_unit.mojo SPLIT_OP_SEAM). A leaf: no
imports, so the single forms, their split forms (capi/split/front/**) and the unit roots read the same words. Id 500
(the nbr stack's whole host k-NN search) is core/seam_ids_nbr.mojo's, beside the stack's other searches.

THE RULE: each seam here is crossed once per function plan or once per whole operation, never per row, element,
iteration or step; the split form resolves its answer through the owning unit and the caller keeps it (a function
plan holds its row for the process)."""

# ---- pkpd/seam_pkpd.mojo: the pkpd operations table of this column, the linalg function table's companion
#: (decomposition/function_rows_f3a.mojo `fn_f3a_route`, once per function plan). Layout: addresses [the caller's Int
#: the unit writes the entry's code address into] | ints [] . Answered by the pharma unit (pkpd/seam_pkpd_answer.mojo).
comptime SEAM_STATS_PKPD_ENTRY = 501

# ---- x_prep/seam_cls_run.mojo `seam_cls_borrowed_run_at`: one whole classifier x_prep program run
#: (x_prep/prep_classify_run.mojo `cls_borrowed_run_body`), asked by x_prep/cls_run_seam.mojo `cls_borrowed_run` once
#: per program run of a NaiveBayes / Discriminant member operation, a covariance function or an RFE fit. Layout:
#: addresses [plan ClsRunPlan, program ClsProgram, sources List[ClsBorrowed], kept Int, done Optional[ClsBorrowedDone]]
#: | ints [scope]. Answered by the prep unit (capi/split/unit_prep.mojo).
comptime SEAM_PREP_CLS_RUN = 502

# ---- cluster/seam_kmeans_ivf.mojo (audit of lane untangle2-map, 2026-12-09, section I): the k-means steps the nbr
#: stack's IVF-Flat device build and extend run (ivf/impl/neighbors/ivf_flat/ivf_flat_build.mojo, through the typed leaf
#: cluster/kmeans_ivf_seam.mojo), answered by the cluster unit (cluster/seam_kmeans_ivf_answer.mojo) on the caller's
#: DeviceContext and device buffers BY ADDRESS, in a GPU build only. Each once per index build (the fit, the fresh
#: assignment and the scale) or once per extend (the assignment); nothing per row, per list or per iteration.
#: 503 the traced fit (cluster/impl/detail/kmeans.mojo `kmeans_fit_main_traced`, its result not read). Layout:
#: addresses [ctx, x, weights, centroids, labels, params KMeansParams, sum_scale Float32, weight_scale Float32,
#: trace IdentityTrace, tag_prefix String] | ints [n_samples, n_features].
comptime SEAM_CLUSTER_KMEANS_FIT_TRACED = 503
#: 504 one assignment pass (cluster/impl/kmeans.mojo `predict`). Layout: addresses [ctx, x, x_norm, centroids, labels,
#: min_dist, params KMeansParams] | ints [n_samples, n_features].
comptime SEAM_CLUSTER_KMEANS_PREDICT = 504
#: 505 the device fixed-point scale (cluster/estimator.mojo `plan_sum_scale`). Layout: addresses [ctx, x, the caller's
#: Float64 the answer is written into] | ints [n_samples, n_features].
comptime SEAM_CLUSTER_PLAN_SUM_SCALE = 505

# ---- kernel_methods/seam_km.mojo (lane w8-core, 2026-12-12): the kernel methods provider table of this column, named by
#: KernelRidge's row (kernel unit) and KernelPCA's fourth slot (cluster unit: the pre-image map of
#: fit_inverse_transform=True), once per route; the split form keeps the answer per section for the process. Layout:
#: addresses [the caller's Int the unit writes the entry's code address into] | ints []. Answered by the kernel unit
#: (kernel_methods/seam_km_answer.mojo).
comptime SEAM_KERNEL_KM_ENTRY = 506

# ---- cluster/seam_kmeans_ivf.mojo again (lane w1083, 2026-12-28): the assignment of rows on the device to given centers
#: with its row norms (cluster/estimator.mojo `kmeans_predict_device`), asked by SpectralClustering's device predict once a
#: call (spectral/impl/spectral_predict.mojo, through the typed leaf cluster/kmeans_ivf_seam.mojo). SpectralClustering's
#: device fit asks 503 (without a trace), 504 and 505 once each. Layout: addresses [ctx, x, centroids, labels] |
#: ints [n_samples, n_features, n_clusters, metric]. Answered by the cluster unit in a GPU build only.
comptime SEAM_CLUSTER_KMEANS_ASSIGN = 507

# ---- x_cluster/seam_spectral_assign.mojo (lane w1083): the spectral label assignment entry of this column
#: (x_cluster/spectral_assignment_api.mojo `spectral_assign_native_v1`), the Spectral route's third slot, once per route;
#: the split form keeps the answer per section for the process. Layout: addresses [the caller's Int the unit writes the
#: entry's code address into] | ints []. Answered by the cluster unit (x_cluster/seam_spectral_assign_answer.mojo).
comptime SEAM_CLUSTER_SPECTRAL_ASSIGN = 508
