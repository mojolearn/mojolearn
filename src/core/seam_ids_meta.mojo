# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEAM IDS OF LANE untangle2-meta (2026-12-09), in its range 540-579: the ids the trees, linear, cluster and
linalg units answer under core/split_unit.mojo SPLIT_OP_SEAM for the meta / model-selection / stats / series families'
coarse uses of their code. A leaf: no imports, so each single form, its split form (capi/split/front/<same path>,
staged over it in a split build) and the unit root read the same words.

THE RULE: a coarse use (an entry address named once per construction or plan, a whole fit's step run once per fit or
per fold) goes through these seams; nothing here is called per row, per element, per iteration or per tree node.
"""

# ---- xtrees/seam_trees_glue.mojo: the x_trees glue entry (the META plan's second route, the trees glue every META
# kind calls through an EntryRef), handed out once per META construction / model-selection operation
#: no ints after the seam id; the answer (result word) the code address of `x_trees_glue_v1`.
comptime SEAM_TREES_GLUE = 540

# ---- ensemble/seam_rsf.mojo: the random survival forest's tables (the Survx route's third and fourth slots; the RSF
# fit and predict are the forest's level kernels over the RSF objective, compiled in the trees unit), handed out once
# per Survx route (construction)
#: no ints after the seam id; the answer the code address of the table. The host table on the CPU column only, the
#: device table and the resident release entry on a GPU column only (the rows name each on that column only).
comptime SEAM_RSF_HOST_TABLE = 541
comptime SEAM_RSF_DEVICE_TABLE = 542
comptime SEAM_RSF_RELEASE = 543
#: the number of RSF entries a split build keeps per section (capi/split/front/ensemble/seam_rsf.mojo)
comptime SEAM_RSF_ENTRIES = 3

# ---- the device-context seams (audit of lane untangle2-meta, 2026-12-09: OWED O9 / O10). A unit's device fit is asked
# once per fit (O10) / once per fitted nuisance model (O9) with the caller's DeviceContext and device buffers BY ADDRESS
# (the one process context of the caller's named slot, core/neural_context.mojo `process_ctx`; no context is created or
# copied): the callee's kernels stay compiled in, and are launched by, the unit that holds them.
#: O9, glm/qn_infer.mojo `qn_scores_resident` (the linear unit; glm/seam_qn_scores.mojo, written by lane untangle3): the
#: weight buffer is created in the CALLER's image (the split form) and the unit fills it (`qn_scores_into`): addresses
#: [ctx, x, coef words, scores, w]; ints after the id [n_rows, n_features, fit_intercept (1/0), n_targets]; no answer.
comptime SEAM_QN_SCORES_RESIDENT = 544
#: O10, cluster/estimator.mojo `kmeans_fit_rows_resident` (the cluster unit; cluster/seam_kmeans_resident.mojo):
#: addresses [ctx, x, centroids, labels, tol (Float64), seed (UInt64), oversampling (Float64)]; ints after the id
#: [n_samples, n_features, n_clusters, max_iter, n_init, init, metric]; no answer word (the caller discards the result).
comptime SEAM_KMEANS_ROWS_RESIDENT = 545

# ---- glm/seam_ridge_multi.mojo (lane w1090): MultiOutputRegressor's Ridge in one program, a `fast` route alone
#: the linear unit publishes its ridge multi table (glm/linear_multi_device.mojo): no address, no int after the id, no
#: answer. Asked once a process, by the first such fit.
comptime SEAM_RIDGE_MULTI_TABLE = 546
