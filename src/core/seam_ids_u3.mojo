# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEAM IDS OF LANE untangle3 (2026-12-09), in its range 600-639: the ids a unit answers under
core/split_unit.mojo SPLIT_OP_SEAM for another family's coarse use of its code. A leaf: no imports, so each single form,
its split form (capi/split/front/<same path>, staged over it in a split build) and the unit root read the same words.

THE RULE: a coarse use (a whole fit's run, a whole build's loop) goes through these seams ONCE per public operation; the
loops (rounds, subspaces, rows) run inside the unit that answers. Nothing here is called per row, per round, per
subspace, per tree or per step.
"""

# ---- xtrees/seam_ada_fit.mojo: one AdaBoost fit's boosting rounds (xtrees/trees_ada_fit_run.mojo `ada_fit_run`, the
# forest member's run and the per-round loop), asked by the META member (ensemble/ensemble_member.mojo `_fit_ada`) once
# per AdaBoost fit; answered by the trees unit (capi/split/unit_trees.mojo).
#: addresses [the caller's AdaFitPlan, the caller's AdaFitResult (the unit assigns the run's result into it)]; no ints
#: after the id; no answer word.
comptime SEAM_META_ADA_FIT = 600

# ---- cluster/seam_pq_codebooks.mojo: the IVF-PQ device build's subspace codebooks (cluster/pq_codebooks_device.mojo
# `pq_codebooks_subspaces`: per subspace the gather kernel and the k-means fit), asked by the nbr stack's IVF-PQ build
# (x_ann/ivf_pq_device.mojo `_codebooks`) once per PQ build; answered by the cluster unit in a GPU build.
#: addresses [ctx (DeviceContext), dr (float32 DeviceBuffer), drows (int32 DeviceBuffer), rows (List[Int]), codebooks
#: (List[Float32]), cbs (AnnStages)]; ints after the id [use_rows (1/0), n_train, rot_dim, pq_dim, pq_len, n_codes,
#: pq_iters, seed, cb_len]; no answer word.
comptime SEAM_PQ_CODEBOOKS = 601

# ---- spectral/seam_umap_spectral.mojo: UMAP's spectral start, solved by the cluster family (spectral/umap_spectral_init.mojo,
# spectral/host/umap_spectral_components_host.mojo), asked by the UMAP family once per UMAP fit's init (the device
# sparse starts of umap/sparse_estimator.mojo and the dense start of umap/spectral_init_dense.mojo; the host starts of
# umap/host/umap_oracle.mojo); answered by the spectral unit (the device two in a GPU build, the host two on every column).
#: device whole graph: addresses [ctx, rows (int32 DeviceBuffer), cols (int32), vals (float32), seed (UInt64), the caller's
#: List[Float32] (assigned the embedding)]; ints after the id [n_samples, nnz, n_components, n_neighbors, truncated_svd
#: (init='tswspectral')]; no answer word.
comptime SEAM_UMAP_SPECTRAL_COO = 602
#: device components report: SEAM_UMAP_SPECTRAL_COO's layout without truncated_svd, the sixth address the caller's SpectralInitReport.
comptime SEAM_UMAP_SPECTRAL_COO_REPORT = 603
#: host whole graph: addresses [the caller's CooGraph, the caller's List[Float32] (assigned the embedding), seed (UInt64)];
#: ints after the id [n_samples, n_components, truncated_svd]; no answer word.
comptime SEAM_UMAP_SPECTRAL_WHOLE_HOST = 604
#: host components report: addresses [the caller's CooGraph, the caller's SpectralInitReport, seed (UInt64)]; ints
#: after the id [n_components]; no answer word.
comptime SEAM_UMAP_SPECTRAL_REPORT_HOST = 605

# ---- ensemble/seam_meta_iterimp.mojo: the IterativeImputer owner (x_prep/meta_iterimp_owner.mojo, the prep stack)
# adopting the META member's ITERIMP kind (untangle-classical-AUDIT F, O6): the META member's entry address, once per
# IterativeImputer construction, and the held steps lent to its ITERIMP state, once per fit of a supplied estimator;
# answered by the meta unit (capi/split/unit_meta.mojo), which compiles the META member.
#: addresses [the caller's Int (assigned the code address of ensemble_member_v2)]; no ints after the id.
comptime SEAM_META_ENSEMBLE_ENTRY = 606
#: addresses [the caller's List[IterImpHeldStep] (taken: left empty)]; ints after the id [state, gil]; no answer word.
comptime SEAM_META_ITERIMP_ADOPT = 607
#: (lane w35-core) THE IMPUTER'S OWN ENTRY's one nested plan (ensemble/ensemble_member.mojo `meta_plan_wrapped`), once
#: per IterativeImputer NEW whose word 1 names one: addresses [the caller's MemberPlan (assigned the plan), the caller's
#: Int (assigned the foreign state H, 0: none)]; ints after the id [the entry handle]; no answer word.
comptime SEAM_META_ITERIMP_WRAPPED = 608

# ---- cluster/seam_neighbor_tree.mojo: the KD or ball tree an Isomap or LocallyLinearEmbedding state holds
# (decomposition/xdecomp_member.mojo), built and asked once per fit or transform with a tree word
# (cluster/neighbor_search.mojo `neighbor_state_tree`), and dropped (`neighbor_state_drop`); answered by the cluster unit on
# every column (lane w767; the state's own tree: lane w997).
#: addresses [the caller's StateTree (cluster/tree_state.mojo), the n x d float32 rows (0: the tree stands), the nq x d
#: float32 queries (the rows themselves with `others`), the float32 distances (nq x k, or nq x n of a radius query), the
#: nq x k float32 row numbers (0: none)], each of the last four a host address or, on a GPU library, a slot's word; ints
#: after the id [1 LocallyLinearEmbedding / 0 Isomap (the name in a refusal), kind (0: drop the tree, no other word is
#: read), n, d, code, the bits of the float64 power, nq, k, the bits of the float64 radius (below 0: the k nearest),
#: others (1/0)]; no answer word. A code of 2000 and above (cluster/neighbor_words.mojo NEIGHBOR_CODE_MOVED): the callee
#: moves the rows and the queries by the map the caller's StateTree holds.
comptime SEAM_NEIGHBOR_TREE = 609

# ---- spectral/seam_sparse_linalg.mojo: one operation of the entry "mojolearn.sparse.linalg.v1"
# (spectral/sparse_linalg_fn_entry.mojo), asked by Ridge once per target of a fit with solver='lsqr' or 'sparse_cg'
# (glm/ridge_named_run.mojo); answered by the spectral unit on every column (lane w768a).
#: addresses [the request's addresses (Int words), its ints (Int words), its floats (float64 words), the caller's Int
#: (assigned the RESULT handle)]; ints after the id [the operation, the three counts]; no answer word.
comptime SEAM_SPARSE_LINALG = 610

# ---- optimize/seam_transport.mojo: the least cost of a transport problem by linprog's dual simplex run
# (optimize/transport_lp.mojo `transport_optimum`), asked by scipy.stats.wasserstein_distance_nd (x_prep/stats_shares_entry.mojo)
# once a call; answered by the optimize unit on every column (audit w769).
#: addresses [the m x n float64 costs, the m + n - 1 float64 shares, two float64 for the answer: the cost, 1 (solved) or 0]
#: (host); ints after the id [m, n]; no answer word.
comptime SEAM_TRANSPORT_LP = 611

# ---- spatial/seam_condensed.mojo: pdist's run (spatial/distance_fn_entry.mojo `distance_condensed`), asked by
# scipy.cluster.hierarchy.linkage and optimal_leaf_ordering (hierarchy/linkage_fn.mojo) once a call; answered by the stats
# unit on every column (lane w780).
#: addresses [the n x d float32 observations, the n (n - 1) / 2 float32 distances]; ints after the id [n, d, the
#: metric's PD_* code, 1 when both addresses are device memory of the session's queue (lane w1011) else 0]; no answer word.
comptime SEAM_CONDENSED_DISTANCES = 612

# ---- spatial/seam_pairwise.mojo: rows of pairwise_distances' run (spatial/distance_fn_entry.mojo `distance_rows`), asked by
# TSNE, trustworthiness, MDS, ClassicalMDS, Isomap and OPTICS once a fit (TSNE once a block of rows) that names a metric it
# has no kernel of its own for; answered by the stats unit on every column (lane w1050).
#: addresses [the n x d float32 rows, the float32 distances, the other rows or 0 (the rows themselves)], each a host address
#: or a hand-off word of a slot; ints after the id [n, d, first, rows, the count of the other rows, then the metric's words
#: (core/pairwise_ask.mojo THE INTS)]; no answer word.
comptime SEAM_PAIRWISE_ROWS = 624

# ---- decomposition/seam_matrix_fn.mojo: one operation of the entry "mojolearn.linalg.matrix.v1"
# (decomposition/matrix_fn_entry.mojo), asked by sparse.linalg.funm_multiply_krylov once per restart cycle for the named
# function of its projected matrix (spectral/funm_krylov.mojo); answered by the linalgfn unit on every column
# (lane w811).
#: addresses [the request's addresses (Int words), its ints (Int words), its floats (float64 words), the caller's Int
#: (assigned the RESULT handle)]; ints after the id [the operation, the three counts]; no answer word.
comptime SEAM_MATRIX_FN = 613

# ---- resample/seam_pearson_ci.mojo (lane w816): the bootstrap intervals of Pearson's r (resample/pearson_ci.mojo
# `pearson_bootstrap_intervals`, scipy.stats.bootstrap's own table operation), asked by
# scipy.stats.pearsonr(..).confidence_interval(method=BootstrapMethod()) (x_prep/stats_measures_entry.mojo) once a call;
# answered by the meta unit on every column.
#: addresses [the d x n x 2 float32 pairs, the d float64 lower ends, the d float64 upper ends] (host);
#: ints after the id [d, n, n_resamples, seed, method, alternative, batch, the level's float64 bits]; the answer word is how many tests have a NaN end.
comptime SEAM_PEARSON_CI = 614

# ---- optimize/seam_program_points.mojo (lane w816): a scrambled Sobol' sequence's first points, and a UserObjective's program at
# points (optimize/program_points.mojo), each asked by scipy.stats.sobol_indices of a function (x_prep/stats_kde_entry.mojo)
# once a call; answered by the integrate unit on every column.
#: addresses [the n x d float64 points] (host); ints after the id [n, d, the seed's bits]; no answer word.
comptime SEAM_SOBOL_POINTS = 615
#: addresses [the rows x d float64 points (host), the public function's name (String), the caller's List[Float64] (assigned the
#: rows x outputs values), the caller's Int (assigned the program's outputs)]; ints after the id [the UserObjective's handle,
#: rows, d]; no answer word.
comptime SEAM_PROGRAM_VALUES = 616
#: (lane w1237) the next points of a stats.qmc engine, asked by stats.sampling's quasi-random draws (sampling/sampling_entry.mojo) once a
#: call. Addresses [the n x d float64 points] (the column's own memory: a GPU library's caller lends device words); ints after the id [the engine's handle, 0 for a scrambled Halton sequence, n, d, that
#: sequence's seed's bits]; no answer word.
comptime SEAM_ENGINE_POINTS = 625
#: (lane w864) the same program over an array's windows, places, lines, whole arrays or groups (optimize/program_over.mojo), asked
#: by scipy.ndimage's functions of a caller's function (image/ndi_program_entry.mojo) once a call; answered by the integrate unit
#: on every column. Addresses [the caller's ProgramRequest (its `values`, or the words of its `device` buffer, and `outputs`
#: assigned); the asker's device buffers are read and written on the context they were made on, and are the asker's to free]; no
#: ints after the id; no answer word.
comptime SEAM_PROGRAM_OVER = 618

# ---- decomposition/seam_sparse_product.mojo: the product of two sparse matrices (decomposition/sparse_product_run.mojo),
# asked by utils.extmath.safe_sparse_dot (x_prep/utils_fn_entry.mojo) once a call; answered by the linalgfn unit on
# every column (lane w818). 617 since the merge with lane w816, whose three seams took 614 to 616 (lane w821).
#: addresses [a's sparse descriptor, b's, the caller's Int (assigned the RESULT handle)]; ints after the id [a's dtype
#: word, b's, the rows of a, the columns of a, the columns of b]; no answer word.
comptime SEAM_SPARSE_PRODUCT = 617

# ---- decomposition/seam_sparse_shift.mojo: the entry of the shift-invert operator (decomposition/sparse_shift_run.mojo), asked
# by sparse.linalg.eigsh and eigs (spectral/sparse_shift_solve.mojo) once a call that iterates on a factorization; answered by
# the unit that holds sparse.direct's table, whose sparse LU it is, on every column (lane w990).
#: addresses [the caller's Int (assigned the entry's address)]; no ints after the id; no answer word.
comptime SEAM_SPARSE_SHIFT = 619

# ---- cluster/seam_tree_asked.mojo: a k-d tree built, asked one question and dropped, its rows and its answer on the device
# (cluster/clext_trees.mojo `tree_asked`), asked by scipy.spatial's tree functions (x_neighbors/graph_fn_entry.mojo
# `_kdtree_lent`) once a call that was lent an array on the device; answered by the cluster unit, in a GPU library
# (lane w1024).
#: addresses [the caller's TreeAsk (cluster/tree_ask.mojo; its answer's words are assigned)]; no ints after the id; no
#: answer word.
comptime SEAM_TREE_ASKED = 620

# ---- formats/seam_sparse_make.mojo: a sparse matrix put in the format csc, coo, dia or bsr (formats/sparse_make_entry.mojo
# `sparse_formatted`), asked by datasets.make_sparse_spd_matrix (randstreams/datasets_fn_entry.mojo) once a call that asks
# for one; answered by the sparse constructors' unit on every column (lane w1046).
#: addresses [the matrix' sparse descriptor, the caller's Int (assigned the RESULT handle)]; ints after the id [its rows, its
#: columns, the format (formats/sparse_make_run.mojo SP_*)]; no answer word.
comptime SEAM_SPARSE_FORMATTED = 621

# ---- multigrid/seam_laplacian_cycle.mojo: the multigrid cycle of a graph's Laplacian (multigrid/laplacian_cycle.mojo), asked by
# SpectralEmbedding and SpectralClustering with eigen_solver='amg' (spectral/lobpcg.mojo's two columns) once a fit; answered by
# the multigrid unit on every column (lane w1204a).
#: addresses [the negated Laplacian's int32 offsets, its int32 columns, its float32 values, the n float32 words of a vector it
#: takes to 0 (or 0: ones), the caller's List[UInt32] (assigned the operator's words)] (host); ints after the id [n, the
#: entries]; no answer word.
comptime SEAM_LAPLACIAN_CYCLE = 622

# ---- recsys/seam_als.mojo: alternating least squares over listed entries (recsys/als_estimator.mojo), asked by
# AlternatingLeastSquares (decomposition/xdecomp_member.mojo) once a fit of a sparse matrix or of ratings; answered by the recsys
# unit on every column (lane w1422).
#: addresses [the matrix (dense float32 words or a sparse descriptor, as its dtype word says, each where the word says), the rows x
#: factors float32 first rows of the users, those of the items, both written over with the answer, the passes' float32 losses (0: not
#: asked), one float32 for what the pairs weigh in all, the caller's Int (assigned the loop's nanoseconds)] (host but for the matrix);
#: ints after the id [the dtype word, rows, columns, factors, passes, steps of conjugate gradients (0: exact), 1 for ratings, the pool
#: id of a dense matrix on the device (-1: none; the first address is not read then), the form (0: the fit; lane w1436: 1 and 2 rows made of fitted
#: factors, 3 a score's terms) and the item it is of, the bits of the float64 alpha, those of the penalty]; what the addresses are to the
#: forms 1 to 3: recsys/als_estimator.mojo. No answer word.
comptime SEAM_ALS_LISTED = 626

# ---- decomposition/seam_iteration_factor.mojo: the entry of a sparse matrix factored again and again in one structure
# (decomposition/iteration_factor_run.mojo), asked by the implicit steps of a sparse differential equation (stiff/factor.mojo) once an
# integration; answered by the unit that holds sparse.direct's table, whose sparse LU it is, on every column (lane S11).
#: addresses [the caller's Int (assigned the entry's address)]; no ints after the id; no answer word.
comptime SEAM_ITERATION_FACTOR = 627

# ---- stiff/seam_stiff.mojo: an integration whose state is spread over the column's threads, its linear systems sparse or matrix-free
# (stiff/run.mojo), asked by integrate.solve_ivp and its adjoint (optimize/stiff_call.mojo) once a call that asks for it; answered by
# the stiff unit on every column (lane S11).
#: addresses [the caller's StiffAsk (core/stiff_ask.mojo; its answer's words are assigned)]; no ints after the id; no answer word.
comptime SEAM_STIFF_SOLVE = 628

# ---- spectral/seam_called_solve.mojo: a Krylov solve of a matrix known only by its product, a C function of the asker's
# (spectral/called_run.mojo), asked by the nonlinear solves of finite elements (fem/solve.mojo) once a linear system; answered by the
# spectral unit, which holds the solvers, on every column (lane S12).
#: addresses [the caller's CalledAsk (spectral/called_words.mojo; its `info` is assigned)]; no ints after the id; no answer word.
comptime SEAM_CALLED_SOLVE = 629
