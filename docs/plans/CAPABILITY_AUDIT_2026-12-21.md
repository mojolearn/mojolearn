# Capability audit: SciPy 1.18.1 and scikit-learn 1.9.1 against Mojolearn (2026-12-21)

STATE 2026-12-28 (audit w986a, read name by name at f8786100f4): every name that the table's `missing` and `partly` rows call absent is
served, but `special.round` (brief `small-refusals` of `OPEN_WORK_0.9.2.md`), `sparse.expand_dims` (a sparse matrix here has two
dimensions) and scikit-learn's helpers for writing Python estimators (out of scope, `~/mojolearn-evidence/w818/names.tsv`). The table keeps the
audit's words of its day.

Agent task w592, a reading task. Base: lane/w506 at a141d0c222 (this branch was cut there). The data table is
[capability_audit_2026-12-21.tsv](capability_audit_2026-12-21.tsv): one row per CAPABILITY of a reference (an
operation with its variants), 224 rows, 14 columns (library; module; capability; every reference name that exposes
it; ours = served / served-via / partial / missing / not-planned; where ours is, as a schema file and line; the
review's four questions; in verify; fault arm; priority; task).

Andrew, 2026-12-21: pursue essentially all of scikit-learn's useful computational functionality, count SciPy by
capability and not by exact path, "conduct that capability audit before committing to hundreds of additional
functions", "try to avoid duplicates: we should do everything once and abstract as appropriate", "expose new
things to verify ... inject faults".

What this builds on, not redone here: `docs/plans/SKLEARN_ALIGNMENT_2026-12-20.md` (w511, the 254 scikit-learn
names), `~/mojolearn-evidence/briefs-20261220b/w523-result.md` (tasks A1-A27 for those names: the scikit-learn rows
of the table point at them), `w522-expose-result.md` (tasks T1-T20, the bodies the library already had),
`_decisions_expose_sklearn.md` (the namespace and refusal decisions) and `docs/plans/NO_DUPLICATES_2026-12-20.md`.
Since those, lanes landed A1, A2, A3, A4, A6, A7, A17 and T1-T20; the table is checked against the schema as it is
now.

## How it was read

- Ours: `src/capi/mojolearn_api.json` (generated from `src/core/schema/`): 711 public functions with their module
  (`~/mojolearn-evidence/w592/ours_functions.tsv`) and 466 estimators (`ours_estimators.tsv`); the schema rows'
  file and line (`schema_fn_rows.tsv`, `schema_est_rows.tsv`); enum spellings of every `method=`, `metric=`, `mode=`
  read from the rows; refused parameters are the rows typed `refuse_unless_default` (309 of them,
  `refused_params.tsv`) and the families' `NOT_IMPLEMENTED.tsv` files.
- References: SciPy 1.18.1 and scikit-learn 1.9.1 under `~/mojolearn-wt/w506/.pixi/envs/test/lib/python3.14/site-packages`.
  SciPy names are the autosummary listings of each module's docstring (`scipy_names.tsv`: 1,365 unique module+name
  pairs over 18 modules); scikit-learn names are each module's `__all__` (or its public `class`/`def` lines where a
  module has no `__all__`), 466 names (`sk_names.tsv`), utils and datasets excluded (w523 covers them).
- Verify: a name is "in verify" when a verify test reaches it (the `# reach:` lists of the generated
  `src/core/verify_table_*.mojo`; `verify_reach.txt`); a fault arm exists when `tools/identity_lanes/coverage_sabotage.tsv`
  names the function (`core:<path>`) or a verify test of it (`fn-<module>-<name>...`) in an arm's test list
  (`arm_tokens.txt`, `fn_no_arm.txt`). Native-check arms (`tools/identity_lanes/*.checks`) are not counted (part d).
- Every "missing" row was searched for under the reference's names and ours (`rg` of `src/core/schema` and
  `mojolearn_api.json`, then of `src/` for an internal body); what was found is in the row's `ours_where`.
- Nothing was compiled, run or measured. The extraction pipelines (grep, sed, awk, sort, comm over the files above)
  wrote only under `~/mojolearn-evidence/w592/`.

## (a) The counts, both ways

### By exact path (the old way)

SciPy: 151 of 1,365 module+name pairs have a public function of the same path = 11.1 % (the earlier 9.2 % was taken
before the w530 tasks landed). Per module:

| module | same path | names | | module | same path | names |
|---|---|---|---|---|---|---|
| linalg | 22 | 97 | | sparse | 0 | 34 |
| special | 42 | 342 | | sparse.linalg | 0 | 38 |
| stats | 24 | 297 | | sparse.csgraph | 5 | 26 |
| stats.qmc | 0 | 11 | | spatial | 0 | 18 |
| optimize | 3 | 71 | | spatial.distance | 3 | 27 |
| integrate | 3 | 33 | | spatial.transform | 0 | 4 |
| interpolate | 0 | 56 | | cluster.hierarchy | 5 | 33 |
| ndimage | 0 | 74 | | cluster.vq | 0 | 5 |
| signal | 26 | 158 | | fft | 18 | 41 |

scikit-learn (computational modules, utils and datasets excluded): 392 of 466 public names are ours by name (218
estimators, 174 functions), 1 more under another module (`feature_selection.f_oneway` is our `stats.f_oneway`), 73
missing; of the 73, 34 are displays, callbacks, base classes, module names and constants (not planned, one row),
and 39 are computational (19 capability rows). The w511 count (529 names, 254 missing) included utils and datasets;
of its 254, every name of A1, A2, A3, A4, A6, A7 and A17 is now served.

## Re-read on 2026-12-23 from the schema (agent task w800)

The counts and tables BELOW are 2026-12-21's and are not rewritten: between then and 2026-12-23 the lanes w730 to w796
landed, and the rows they changed are updated IN THE TSV with a `w800 2026-12-23:` note in `ours_where`. Read the TSV,
not the counts below, for what is served today. How this re-read was made, and its limits:

- The truth is the SCHEMA on this branch (`src/core/schema/*.json` and `src/core/schema/functions/*.json`), read by
  `rg` for each reference name of a row; a name with a row there is served, a name with no row is absent, and a row whose
  reference names are only partly there says `partly` and names what is absent or refused. The counts of names per module
  below use the paths of `src/capi/mojolearn_api.json` as an index, with the schema rows it does not have yet
  (`functions/sparse_linalg_direct.json`, `optimize.fmin_cobyla`, the interpolate classes) added from the schema.
- WHAT `[r29]` MEANS (some rows spell it "written, compiled in round r29, run"). The name stood in the schema at commit
  f544294b3b; round r29 compiled the 30 HOST libraries of that commit and ran the host test groups, 79 of 81 without a
  failure. It does not say that a test calls that very name, that the code is unchanged since, or that any GPU ran it.
- WRITTEN ONLY, neither compiled nor run in r29, because the name was added after f544294b3b: every name of
  `functions/cluster_vq.json`, `functions/csgraph_more.json`, `functions/interpolate_objects.json`,
  `functions/sparse_linalg_direct.json`, `functions/spatial_geometry.json` and `functions/spatial_vectors.json`; and in
  older files `optimal_leaf_ordering`, `cut_tree` and `linkage`'s optimal_ordering and wider metric list; `fmin_cobyla` and
  `minimize`'s COBYLA and COBYQA; `solve_ivp`'s LSODA; `interp1d_values`, `barycentric_weights`,
  `barycentric_derivatives`, `krogh_derivatives` and the three `*_univariate_spline_fit` functions.
- The columns after `ours_where` (q1 to q4, in_verify, fault_arm, priority, task) are still 2026-12-21's: a row now `served`
  can still read `n/a` in `in_verify`.
- Nothing was compiled, run or measured: this is reading.
- CORRECTION. The first pass of this re-read, earlier on 2026-12-23, called names absent that have schema rows: cheb2ord,
  ellipap, besselap, lp2hp, lp2bp, lp2bs, the `_zpk` transforms, freqz_zpk, freqs, freqs_zpk, argrelmin and argrelmax; and
  it called cut_tree compiled in r29. The rows are corrected.

What changed since 2026-12-21, by area re-read (every row's new cell names its schema file and line):

| area | 2026-12-21 | 2026-12-23 |
|---|---|---|
| linalg: pinvh, banded Cholesky, banded and general eigenproblems, Schur / Hessenberg / QZ, LDL / CS, the 13 matrix functions, the four equation families, the banded / Toeplitz / circulant solves, the 17 special matrices, the three structure predicates | missing | served (`functions/linalg.json`, `functions/linalg_matrix.json`, `functions/linalg_structured.json`) |
| optimize: minimize_scalar, root_scalar with brentq / bisect / newton, least_squares, curve_fit, leastsq | missing | served (`functions/optimize_scalar.json`, `functions/optimize_lsq.json`, `functions/optimize_older.json`); brenth, ridder and toms748 are `root_scalar`'s method words |
| fft: the Hermitian 2-D and N-D transforms, the eight cosine and sine transforms, the Hankel transform, the fast lengths | missing | served (`functions/fft_hermitian.json`, `functions/fft_real.json`) |
| signal: IIR design and order selection, the band transforms, the frequency responses, 2-D convolution, peak finding, smoothing and order filters, the analytic signal, the chirp-z transform, the waveform generators, lfiltic | missing | served (`functions/signal_filters.json`, `functions/signal_samples.json`, `functions/signal_more.json`) |
| sparse.linalg direct solves and matrix functions | served | served, WRITTEN ONLY (`functions/sparse_linalg_direct.json`) |
| sparse.csgraph: bellman_ford, johnson, the two traversal orders, maximum_flow, min_weight_full_bipartite_matching, reverse_cuthill_mckee | missing | served, WRITTEN ONLY (`functions/csgraph_more.json`) |
| cluster.vq: kmeans, kmeans2, vq, whiten | served through other names | served under SciPy's own names, WRITTEN ONLY (`functions/cluster_vq.json`) |
| spatial: ConvexHull, Delaunay, Voronoi, procrustes, distance_matrix and the 19 per-pair distances | partial | served, WRITTEN ONLY (`functions/spatial_geometry.json`, `functions/spatial_vectors.json`) |
| stats.qmc: LatinHypercube, PoissonDisk, MultivariateNormalQMC, MultinomialQMC, discrepancy, update_discrepancy, geometric_discrepancy, scale | missing | served (`randstream.json`, `functions/stats_qmc.json`); QMCEngine is the base class |
| cluster.hierarchy: cut_tree, optimal leaf ordering, linkage on the other metrics | missing | served, WRITTEN ONLY (`functions/hierarchy_fn.json`) |
| special: the gamma, error, Bessel, elliptic, hypergeometric, Legendre, spheroidal and Mathieu families | mostly missing | 239 of 342 names served (`functions/special*.json`); 82 more are in work, lane w799 |
| stats: 42 continuous families with fit, 7 discrete, 14 multivariate, the tests, summaries, resampling | mostly missing | served (`functions/stats_*.json`); 85 distributions absent |
| integrate: quadrature, solve_ivp, solve_bvp, odeint | mostly missing | served over saved programs (`functions/integrate_quad.json`, `functions/integrate_ivp.json`) |
| ndimage | mostly missing | served (`functions/ndimage*.json`); the six functions of a caller's function take a saved program (lane w864) |
| interpolate | missing | the functions served (`functions/interpolate_*.json`), the classes WRITTEN ONLY (`functions/interpolate_objects.json`) |
| sparse.linalg: Krylov and least-squares solvers, eigsh, eigs, svds | missing | served (`functions/sparse_linalg_solvers.json`) |
| scikit-learn: the estimator and function rows | mostly missing | served, but the exports, the array checks and the constants |
| scikit-learn: the refused parameters | refused | trees, linear, early stopping served; the rest named in the rows |

The TSV's 224 rows now read: 123 served, 8 served through another name, 64 partly, 11 missing, 2 refused, 16 not planned.

### Names per module, 2026-12-23

SciPy: 1,365 public names as each module's own listing gives them (most modules build `__all__` with `dir()`), duplicates
counted once. "Elsewhere" is a name served under another module of ours. "Served" says the name has a schema row, not that
every parameter is taken.

| module | names | served | elsewhere | refused | absent |
|---|---|---|---|---|---|
| cluster.hierarchy | 33 | 7 | 0 | 0 | 26 |
| cluster.vq | 5 | 4 | 0 | 0 | 1 |
| fft | 41 | 35 | 0 | 0 | 6 |
| integrate | 33 | 20 | 0 | 0 | 13 |
| interpolate | 56 | 36 | 0 | 0 | 20 |
| linalg | 97 | 91 | 0 | 0 | 6 |
| ndimage | 74 | 68 | 0 | 6 | 0 |
| optimize | 71 | 47 | 0 | 0 | 24 |
| signal | 158 | 122 | 0 | 0 | 36 |
| sparse | 34 | 0 | 0 | 0 | 34 |
| sparse.csgraph | 26 | 13 | 0 | 0 | 13 |
| sparse.linalg | 38 | 28 | 0 | 0 | 10 |
| spatial | 18 | 5 | 1 | 0 | 12 |
| spatial.distance | 27 | 22 | 0 | 0 | 5 |
| spatial.transform | 4 | 0 | 0 | 0 | 4 |
| special | 342 | 239 | 0 | 0 | 103 |
| stats | 297 | 158 | 2 | 0 | 137 |
| stats.qmc | 11 | 4 | 6 | 0 | 1 |
| total | 1365 | 899 | 9 | 6 | 451 |

scikit-learn 1.9.1: of the 466 names of the computational modules 430 are served, 1 elsewhere (feature_selection.f_oneway is
stats.f_oneway) and 35 absent; of the 46 names of `datasets` 20 are served and 26 absent; of the 32 public names of `utils`
1 is served (murmurhash3_32), 1 elsewhere (resample, `functions/resample.json:57`) and 30 absent; the 5 top-level functions
are absent. No scikit-learn name is refused whole; the refused parameters are named in the TSV's rows.

### The names still absent, by module

SciPy:

- `cluster.hierarchy`: single, complete, average, weighted, centroid, median, ward (method words of `linkage`), fclusterdata,
  leaders, maxRstat, maxdists, maxinconsts, is_valid_linkage, is_valid_im, is_monotonic, is_isomorphic, correspond,
  num_obs_linkage, from_mlab_linkage, to_mlab_linkage, to_tree, ClusterNode, DisjointSet, dendrogram,
  set_link_color_palette, ClusterWarning. `cluster.vq`: ClusterError.
- `fft`: get_workers, set_workers, register_backend, set_backend, set_global_backend, skip_backend.
- `integrate`: OdeSolver, RK23, RK45, DOP853, Radau, BDF, LSODA (method words of `solve_ivp`), DenseOutput, OdeSolution, ode,
  complex_ode, IntegrationWarning, ODEintWarning.
- `interpolate`: AAA, FloaterHormannInterpolator, approximate_taylor_polynomial, BivariateSpline, RectBivariateSpline,
  SmoothBivariateSpline, LSQBivariateSpline, RectSphereBivariateSpline, SmoothSphereBivariateSpline,
  LSQSphereBivariateSpline, bisplrep, bisplev, NdBSpline, NdPPoly, Rbf, generate_knots, make_splrep, make_splprep, splprep,
  interp2d (removed by SciPy itself).
- `linalg`: matrix_balance, find_best_blas_type, get_blas_funcs, get_lapack_funcs, LinAlgError, LinAlgWarning.
- `ndimage`: none absent; generic_filter, generic_filter1d, generic_laplace, geometric_transform, labeled_comprehension and
  vectorized_filter take a saved program (lane w864, 2026-12-25).
- `optimize`: brenth, ridder, toms748 (method words of `root_scalar`), anderson, broyden1, broyden2, diagbroyden,
  excitingmixing, linearmixing (method words of `root`), newton_krylov (`root`'s krylov), BroydenFirst, InverseJacobian,
  KrylovJacobian, BFGS, SR1, HessianUpdateStrategy, LbfgsInvHessProduct, NonlinearConstraint, OptimizeResult, RootResults,
  OptimizeWarning, NoConvergence, show_options, linprog_verbose_callback.
- `signal`: iirnotch, iirpeak, iircomb, gammatone, firwin_2d, findfreqs, band_stop_obj, abcd_normalize, choose_conv_method,
  find_peaks_cwt, vectorstrength, whittaker_henderson, czt_points, CZT, ZoomFFT, ShortTimeFFT, closest_STFT_dual_window, lti,
  dlti, StateSpace, TransferFunction, ZerosPolesGain, dbode, dfreqresp, place_poles, cspline1d, cspline1d_eval, cspline2d,
  qspline1d, qspline1d_eval, qspline2d, spline_filter, gauss_spline, symiirorder1, symiirorder2, BadCoefficients.
- `sparse`: every name (there is no sparse array class): the bsr, coo, csc, csr, dia, dok and lil arrays, sparray, issparse,
  isspmatrix, eye_array, diags_array, random_array, block_array, block_diag, hstack, vstack, kron, kronsum, tril, triu, find,
  expand_dims, permute_dims, swapaxes, matrix_transpose, get_index_dtype, safely_cast_index_arrays, save_npz, load_npz,
  SparseWarning, SparseEfficiencyWarning, and the two submodules, counted in their own lines.
- `sparse.csgraph`: yen, breadth_first_tree, depth_first_tree, maximum_bipartite_matching, structural_rank,
  csgraph_from_dense, csgraph_from_masked, csgraph_masked_from_dense, csgraph_to_dense, csgraph_to_masked,
  construct_dist_matrix, reconstruct_path, NegativeCycleError.
- `sparse.linalg`: lobpcg, funm_multiply_krylov, LinearOperator, aslinearoperator, LaplacianNd, SuperLU, use_solver, ArpackError,
  ArpackNoConvergence, MatrixRankWarning.
- `spatial`: SphericalVoronoi, HalfspaceIntersection, tsearch, geometric_slerp, minkowski_distance, minkowski_distance_p,
  cKDTree, Rectangle, QhullError, convex_hull_plot_2d, delaunay_plot_2d, voronoi_plot_2d. `spatial.distance`:
  directed_hausdorff, is_valid_dm, is_valid_y, num_obs_dm, num_obs_y. `spatial.transform`: Rotation, RotationSpline, Slerp,
  RigidTransform.
- `special`, not in work: the polynomial objects legendre, chebyt, chebyu, chebyc, chebys, jacobi, laguerre, genlaguerre, hermite,
  hermitenorm, gegenbauer, sh_legendre, sh_chebyt, sh_chebyu, sh_jacobi; round; errstate, geterr, seterr,
  SpecialFunctionError, SpecialFunctionWarning.
- `special`, in work on lane w799 (82; schema rows seen on its branch at 6b9561db41, not on this one): assoc_laguerre, bdtrik,
  bdtrin, btdtria, btdtrib, chdtriv, chndtr, chndtridf, chndtrinc, chndtrix, diric, ellip_harm, ellip_harm_2, ellip_normal,
  erf_zeros, fdtridfd, fresnel_zeros, fresnelc_zeros, fresnels_zeros, gdtria, gdtrib, gdtrix, itairy, bei_zeros, beip_zeros,
  ber_zeros, berp_zeros, kei_zeros, keip_zeros, ker_zeros, kerp_zeros, kelvin_zeros, lmbda, log_wright_bessel, lqmn,
  mathieu_even_coef, mathieu_odd_coef, mathieu_modcem1, mathieu_modcem2, mathieu_modsem1, mathieu_modsem2, modfresnelm,
  modfresnelp, nbdtrik, nbdtrin, ncfdtr, ncfdtri, ncfdtridfd, ncfdtridfn, ncfdtrinc, nctdtr, nctdtridf, nctdtrinc, nctdtrit,
  ndtri_exp, nrdtrimn, nrdtrisd, obl_ang1_cv, obl_cv_seq, obl_rad1_cv, obl_rad2, obl_rad2_cv, pbdn_seq, pbdv_seq, pbvv_seq,
  pdtrik, pro_ang1_cv, pro_cv_seq, pro_rad1_cv, pro_rad2, pro_rad2_cv, riccati_jn, riccati_yn, roots_chebyc, roots_chebys,
  roots_sh_chebyt, roots_sh_chebyu, roots_sh_jacobi, roots_sh_legendre, stdtridf, tklmbda, wright_bessel.
- `stats`, distributions: alpha, anglit, arcsine, argus, betabinom, betanbinom, betaprime, boltzmann, bradford, burr, burr12,
  cosine, crystalball, dgamma, dlaplace, dpareto_lognorm, dweibull, erlang, exponnorm, fatiguelife, foldcauchy, foldnorm,
  gausshyper, genexpon, gengamma, genhalflogistic, genhyperbolic, geninvgauss, genlogistic, gennorm, gibrat, halfgennorm,
  halflogistic, hypsecant, invweibull, irwinhall, jf_skew_t, kappa3, kappa4, ksone, kstwo, kstwobign, landau,
  laplace_asymmetric, levy, levy_l, levy_stable, logser, loguniform, lomax, matrix_t, mielke, moyal, nakagami,
  nchypergeom_fisher, nchypergeom_wallenius, nhypergeom, normal_inverse_gamma, norminvgauss, pearson3, planck, poisson_binom,
  powerlognorm, powernorm, random_table, rdist, recipinvgauss, rel_breitwigner, rice, semicircular, skellam, skewcauchy,
  studentized_range, trapezoid, truncexpon, truncpareto, truncweibull_min, tukeylambda, uniform_direction, vonmises_line,
  wald, wrapcauchy, yulesimon, zipf, zipfian. (rv_continuous, rv_discrete, rv_histogram, Normal, Uniform, Binomial, Logistic,
  Mixture, Covariance, CensoredData, make_distribution, order_statistic, truncate, abs, exp, log: written by lane w805.)
- `stats`, functions: bws_test, skewtest, kurtosistest, poisson_means_test, multiscale_graphcorr, spearmanrho,
  monte_carlo_test, BootstrapMethod, power, quantile, estimated_cdf, expectile, lmoment, obrientransform, sigmaclip, fit,
  bayes_mvs, mvsdist, sobol_indices, gaussian_kde (KernelDensity is the near one), logrank (`logrank_test`), boxcox,
  boxcox_llf, boxcox_normmax, yeojohnson, yeojohnson_llf, yeojohnson_normmax (PowerTransformer), boxcox_normplot,
  yeojohnson_normplot, ppcc_max, ppcc_plot, probplot. (FitError and the three warnings: lane w805.) `stats.contingency`, whose
  names the count leaves out: relative_risk, odds_ratio. (`stats.qmc.QMCEngine`: lane w805.)

scikit-learn:

- `calibration`: CalibrationDisplay. `callback`: all 8 names. `compose`: make_column_selector. `ensemble`: BaseEnsemble.
  `feature_extraction.text`: ENGLISH_STOP_WORDS. `feature_selection`: SelectorMixin. `inspection`: DecisionBoundaryDisplay,
  PartialDependenceDisplay.
- `metrics`: ConfusionMatrixDisplay, DetCurveDisplay, DistanceMetric, PrecisionRecallDisplay, PredictionErrorDisplay,
  RocCurveDisplay. `metrics.pairwise`: check_paired_arrays, check_pairwise_arrays, distance_metrics, kernel_metrics.
- `model_selection`: BaseCrossValidator, BaseShuffleSplit, LearningCurveDisplay, ValidationCurveDisplay. `neighbors`:
  VALID_METRICS, VALID_METRICS_SPARSE. `tree`: BaseDecisionTree, export_graphviz, export_text, plot_tree.
- `datasets`: the 11 load_* names, the 12 fetch_* names, dump_svmlight_file, get_data_home, clear_data_home.
- `utils`: Bunch, Tags and its five parts, get_tags, DataConversionWarning, all_estimators, as_float_array,
  assert_all_finite, check_X_y, check_array, check_consistent_length, check_random_state, check_scalar, check_symmetric,
  column_or_1d, compute_class_weight, compute_sample_weight, deprecated, estimator_html_repr, gen_batches, gen_even_slices,
  indexable, metadata_routing, safe_mask, safe_sqr, shuffle; and the helpers of its submodules but
  utils.graph.single_source_shortest_path_length.
- top level: clone, get_config, set_config, config_context, show_versions.

Lane w818 (2026-12-24; written, not compiled, not run) went through this list. Served by it: ENGLISH_STOP_WORDS,
VALID_METRICS, VALID_METRICS_SPARSE, DistanceMetric, make_column_selector, export_text, export_graphviz, the three svmlight
functions, clone, get_config, set_config, and the numerical functions of `utils`, `utils.extmath`, `utils.sparsefuncs` and
`utils.random` (`functions/utils.json`, `utils_extmath.json`, `utils_sparsefuncs.json`, `utils_random.json`,
`metrics_reduced.json`, `datasets_svmlight.json`, `base.json`, `tree.json`, `config.json`, `compose.json`). Served under
another name: distance_metrics and kernel_metrics (the constants of `metrics.pairwise`), show_versions
(`runtime_report`), resample (`resample.resample`), stable_cumsum (`cumsum`). The rest is out of scope or refused, each
with its reason in `~/mojolearn-evidence/w818/names.tsv`: drawing objects, Python base classes and callbacks, helpers for
writing Python estimators, bundled and downloaded data.

### By capability (this audit)

SciPy, 186 capability rows (171 plannable):

| module | served | served through a parameter or another module | partial | missing | not planned |
|---|---|---|---|---|---|
| linalg | 6 | 0 | 4 | 11 | 1 |
| special | 7 | 0 | 0 | 13 | 1 |
| stats | 5 | 5 | 6 | 14 | 2 |
| optimize | 2 | 3 | 3 | 8 | 1 |
| integrate | 1 | 0 | 1 | 4 | 1 |
| interpolate | 0 | 0 | 1 | 8 | 1 |
| ndimage | 0 | 1 | 3 | 5 | 1 |
| signal | 3 | 0 | 5 | 12 | 1 |
| fft | 2 | 0 | 0 | 4 | 1 |
| sparse | 0 | 0 | 1 | 1 | 0 |
| sparse.linalg | 0 | 0 | 1 | 4 | 2 |
| sparse.csgraph | 3 | 0 | 1 | 5 | 0 |
| spatial.distance | 2 | 1 | 1 | 1 | 0 |
| spatial (+ transform) | 0 | 1 | 5 | 0 | 1 |
| cluster.hierarchy | 2 | 1 | 1 | 2 | 2 |
| cluster.vq | 0 | 1 | 0 | 0 | 0 |
| total | 33 | 13 | 33 | 92 | 15 |

So 46 of 171 plannable SciPy capabilities are served whole (27 %), 33 in part (19 %), 92 not at all (54 %). The
"missing" rows are wide (one row is a family: the Krylov solvers, the Bessel functions, the 25 common continuous
distributions), so the gap in work is larger than 54 % of rows suggests in special, stats and interpolate, and
smaller in spatial, csgraph and linalg.

scikit-learn: every computational estimator and function by name except the 39 names of 19 capability rows (Birch,
FeatureAgglomeration, the biclusterings, GraphicalLasso(CV) and graphical_lasso, PLSSVD, MiniBatchNMF, the two
dummies, image patches and grid graphs, six GP kernels, DistanceMetric, BallTree/KDTree and the two neighbour
transformers, NCA, BernoulliRBM, NuSVC/NuSVR, ExtraTree*, the two tree exports; plus datasets and utils as w523 has
them). Of the EXISTING estimators, 12 capability rows are partial: parameters that change the mathematics are refused
(ccp_alpha, monotonic_cst, positive, precompute, early_stopping, average, warm_start, kernel_params, metric_params,
the ARPACK solvers, Matern's general nu, multi-output GP, covariance_estimator, sparse outputs, t-SNE's stopping
rules, densMAP; the full list with each estimator is `~/mojolearn-evidence/w592/refused_params.tsv`).

### Where the exact path OVERSTATES coverage (a name that exists but refuses part of the reference)

- `sparse.csgraph.shortest_path`: a negative weight is refused; methods 'BF' and 'J' are accepted by name and refused
  for the weights they exist for (functions/csgraph.json:59, :70).
- `optimize.minimize`: 3 of SciPy's 14 methods; the default is always 'L-BFGS-B' where SciPy chooses by bounds and
  constraints (functions/optimize.json:120).
- `optimize.linprog`: 'simplex', 'revised simplex', 'pdlp'; SciPy's default 'highs' and 'highs-ds' / 'highs-ipm' are
  not accepted, and our default is 'simplex' (functions/optimize.json:72).
- `cluster.hierarchy.linkage`: 6 of the 19 metrics SciPy allows; `optimal_ordering=True` refused
  (functions/hierarchy_fn.json:21, :22).
- `stats.norm|t|chi2|f|gamma|beta`: 6 methods each of SciPy's ~20 (no logcdf, logsf, rvs, fit, moments, entropy,
  interval).
- `special`: of the 42 served names, several are the ones the library needed; the families around them are missing
  (Bessel beyond i0, the binomial/Poisson/negative-binomial distribution functions, inverses of erf).
- scikit-learn estimators served by name with refused mathematics: trees (ccp_alpha, monotonic_cst), Lasso /
  ElasticNet (positive, precompute), LinearRegression / Ridge (positive), PCA / TruncatedSVD (arpack), SpectralEmbedding
  / SpectralClustering / Isomap / LLE (arpack), every k-NN estimator (metric_params), Matern (general nu), GPR
  (multi-output y), SGD / Perceptron / MLP (early_stopping, average).
- (lane w689, 2026-12-23) SERVED: `selection='random'` of Lasso, ElasticNet, LassoCV, ElasticNetCV, the four
  MultiTask forms and lasso_path / enet_path (scikit-learn's law, with replacement, from Mojolearn's own seeded
  stream; refused_params_2026-12-23.tsv rows "DONE lane w689", capability_audit_2026-12-21.tsv "random coordinate
  order").
- (lane w698, 2026-12-22) SERVED: `early_stopping` / `validation_fraction` of SGDClassifier, SGDRegressor, Perceptron,
  PassiveAggressive*, MLPClassifier and MLPRegressor, `average` of the SGD family (refused_params_2026-12-23.tsv rows
  "DONE lane w698"). Still open in E3: the MLPs' warm_start.

### Where the exact path UNDERSTATES coverage (served through a parameter, a method or another module)

- `spatial.distance.cdist` / `pdist` serve 19 metrics: SciPy's 19 per-pair functions (`euclidean`, `cosine`,
  `mahalanobis`, `jensenshannon`, ...) are `cdist(metric=)` with one row each.
- `signal.get_window` serves all 25 windows of `scipy.signal.windows` by name (signal/windows.mojo:9; `dpss` is also
  its own name).
- `cluster.hierarchy.linkage(method=)` serves the 7 method functions (`single`, `complete`, `average`, `weighted`,
  `centroid`, `median`, `ward`).
- `sparse.csgraph.shortest_path(method='FW')` serves `floyd_warshall` for non-negative weights.
- `scipy.ndimage` names under other modules: `image.zoom`, `image.map_coordinates`, `image.spline_filter`,
  `image.spline_filter1d`, `medimg.affine_transform`, `medimg.binary_erosion|dilation|opening|closing|fill_holes`,
  `medimg.label` (12 names).
- `scipy.stats.bootstrap`, `permutation_test` are `resample.bootstrap`, `resample.permutation_test`, with
  `PermutationMethod`, `MonteCarloMethod` classes; `stats.qmc.Sobol` / `Halton` are top-level `Sobol` / `Halton`.
- `stats.skew` / `kurtosis` are fields of `stats.describe` (functions/stats.json:478).
- `stats.boxcox` / `yeojohnson` are `PowerTransformer(method=)`; `stats.gaussian_kde` is `KernelDensity`;
  `optimize.isotonic_regression` is `isotonic.isotonic_regression`; `cluster.vq.kmeans` / `vq` are `KMeans` /
  `cluster.k_means` / `pairwise_distances_argmin`.
- The `rvs` of distributions: `RandomStream` draws normal, standard_t, gamma, beta, binomial, poisson, dirichlet,
  multivariate_normal, lognormal, exponential, uniform. (Lanes w705b, w745: `stats.<dist>.rvs` of the 42 continuous
  distributions, by inversion.)
- `optimize.approx_fprime` / `check_grad`: `ops.gradcheck`; `optimize.rosen`: `minimize(fun='rosenbrock')`.
- `spatial.Delaunay` (edges only) inside `spatial_neighbors` (x_neighbors/spatial_exact.mojo, exact predicates);
  `spatial.transform.Rotation` in part through the astro quaternion functions.

## (b) The work, as agent tasks that do not overlap in files

Common to every task (as w523 section 3.0 states it, not repeated per row): one schema row per name in the
reference's module with the reference's signature, entry naming the ONE body; the verify test is a CASE of the
existing test where the body is shared, else its own `fn-<module>-<name>` test from the row's `conformance.verify`;
the fault arm is one patch changing one arithmetic step of the new body plus its row in
`tools/identity_lanes/coverage_sabotage.tsv` naming the new tests (one body, one arm: a form on an armed body adds
its tests to that arm); Care (a new parameter read once per call, a compile-time variant where it changes an inner
loop; existing callers pay nothing); a user function (objective, integrand, right-hand side, residual) is a saved
`mojolearn.ops` program, the form `optimize.minimize`'s `user_objective` already takes; a Python callable is refused
by name. Bits change wherever a caller moves onto a shared body (every column together). The unit is where the
task's rows and table live (`tools/ops/capi_units.json`); a task rebuilds only that unit.

Order inside a shared schema file is stated ("after"). No two tasks edit one Mojo file except where "after" orders
them.

### First: linear algebra, optimisation, statistical computing, differential equations, sparse mathematics

| # | Task | Body it extends (one body) | Names and parameters it adds | Verify test / fault arm | Unit |
|---|---|---|---|---|---|
| 1 | C1 linalg: general eigenproblem and Schur | NEW Hessenberg reduction + Francis double-shift QR in `src/x_decomp/eig_general*.mojo` on the Householder cells of `gemm/linalg_fn_entry.mojo` `_qr`; the unreached Hessenberg/Schur path of `tsa/impl/linalg/batched/matrix.mojo:10` folded onto it | `linalg.eig`, `eigvals`, `cdf2rdf`, `schur`, `rsf2csf`, `hessenberg`, `qz`, `ordqz`, `lu` (P, L, U on lu_factor's body), `rq`, `qr_multiply`, `null_space`, `orth`, `subspace_angles`, `ldl`, `cossin`, `diagsvd` | `fn-linalg-eig` (companion and defective cases), `fn-linalg-schur`; arm: the shift's sign | decomposition |
| 2 | C5 optimize: local minimisers, scalar minimisation, roots | `optimize/optimize_fn_entry.mojo` (L-BFGS-B, Nelder-Mead, SLSQP); BFGS of `nlme/driver.mojo:11`; the QN line search `glm/impl/qn/` | `minimize(method=)` BFGS, CG, Newton-CG, Powell, TNC, COBYLA, COBYQA, trust-constr, dogleg, trust-ncg, trust-exact, trust-krylov; SciPy's default method rule; `minimize_scalar`, `root_scalar`, `brentq`, `brenth`, `bisect`, `ridder`, `toms748`, `newton`, `fixed_point`, `root`, `fsolve` and the Broyden family; `approx_fprime`, `check_grad` (on `ops.gradcheck`), `rosen*`; the legacy `fmin*` names last (SciPy's own second names) | cases of `optimize.minimize`'s test per method (rosenbrock from SciPy's docstring); `fn-optimize-root-scalar`; arm: the line search's curvature test | stats |
| 3 | C6 optimize: least squares (after C5 in functions/optimize.json) | NEW `optimize/lsq_*.mojo` on the LM / Gauss-Newton step of `x_linear/glm.mojo:314` and `arima/impl/linalg/batched/least_squares.mojo` householder_qr_solve | `least_squares` (trf, dogbox, lm; loss=), `curve_fit`, `leastsq`, `nnls` (Lawson-Hanson), `lsq_linear`; nnls is then the body of LinearRegression(positive) (E2) | `fn-optimize-least-squares`, `fn-optimize-nnls`; arm: the trust-region radius update | stats |
| 4 | C9 stats: distribution methods and the discrete distributions | `core/special_tails_entry.mojo` over `core/tails_d64.mojo` (betainc, gammainc); RandomStream draws (`randstreams/`) | for norm, t, chi2, f, gamma, beta: `logcdf`, `logsf`, `rvs`, `entropy`, `mean`, `var`, `std`, `median`, `moment`, `stats`, `interval`, `fit` (MLE, on C5); `poisson`, `binom`, `nbinom`, `geom`, `bernoulli`, `hypergeom`, `randint` (pmf, logpmf, cdf, sf, ppf, isf, rvs); `special.bdtr*`, `nbdtr*`, `pdtr*`, `kolmogorov`, `smirnov` and inverses | cases of the stats.<dist> tests; `fn-stats-poisson`, `fn-stats-binom`; arm: the continued fraction's stopping test in tails_d64 | metricsfn |
| 5 | C15 integrate: initial value problems | `pkpd/ode_bodies.mojo:369` `_rk45_step`, `:441` dense output, `:523` `_bdf_step` (SciPy's RK45 and BDF), the right-hand side as a saved ops program | `solve_ivp` (RK23, RK45, DOP853, Radau, BDF, LSODA; dense_output, events of the ops-program form, t_eval, rtol/atol), `OdeSolution`, `odeint`; `solve_bvp` last | `fn-integrate-solve-ivp` (exponential decay, Van der Pol stiff case); arm: the step-size factor; `pharmacometrics.simulate` keeps calling the same step bodies | stats |
| 6 | C17 sparse.linalg: Krylov solvers and sparse eigenvalues | NEW CSR SpMV body; the thick-restart Lanczos of `spectral/spectral_member.mojo` / `umap/spectral_components_math.mojo:49` made the one public eigensolver | `cg`, `minres`, `gmres`, `lgmres`, `bicg`, `bicgstab`, `cgs`, `qmr`, `tfqmr`, `gcrotmk`, `lsqr`, `lsmr`, `eigsh`, `svds`, `lobpcg`, `eigs` (needs C1), `spsolve`, `spsolve_triangular`, `splu`, `spilu`, `factorized`, sparse `expm_multiply`, `norm`, `onenormest` | `fn-sparse-linalg-cg`, `-eigsh`, `-svds`; arm: the Lanczos reorthogonalisation; the spectral estimators' tests move with the body | decomposition |
| 7 | C12a stats: rank, k-sample and Kolmogorov-Smirnov tests | `x_prep/stats_entry.mojo` (rankdata ties, t and chi-square tails); KS tails of `survival/scorecard_fn_entry.mojo` | `kruskal`, `friedmanchisquare`, `levene`, `bartlett`, `fligner`, `mood`, `ansari`, `alexandergovern`, `brunnermunzel`, `anderson_ksamp`, `cramervonmises_2samp`, `epps_singleton_2samp`, `bws_test`, `median_test`, `page_trend_test`, `quantile_test`, `ks_1samp`, `kstest`, `cramervonmises`, `goodness_of_fit`, `ttest_ind_from_stats`, `tiecorrect` | `fn-stats-<name>` from SciPy docstring examples; arm: the tie correction | metricsfn |
| 8 | C12b stats: normality, exact and post-hoc tests (after C12a in functions/stats.json) | NEW `x_prep/stats_tests2_entry.mojo` on describe's moments (`x_prep/stats_measures_entry.mojo`) and C9's binom / hypergeom | `shapiro`, `anderson`, `normaltest`, `skewtest`, `kurtosistest`, `jarque_bera`, `fisher_exact`, `barnard_exact`, `boschloo_exact`, `binomtest`, `chisquare`, `power_divergence`, `poisson_means_test`, `contingency.*`, `tukey_hsd`, `dunnett` (studentized_range from C10), `combine_pvalues` | `fn-stats-<name>`; arm: Shapiro's coefficient polynomial | metricsfn |
| 9 | C19b special: Bessel functions | NEW `core/special_bessel*.mojo` (float32 identical and the D64 forms, as core/special_scalar.mojo and core/special_d64.mojo are) | `kv`, `kve`, `iv`, `ive`, `jv`, `jve`, `yv`, `yve`, `i0e`, `i1`, `i1e`, `k0`, `k0e`, `k1`, `k1e`, `kn`, `jn`, `yn`, `j0`, `j1`, `y0`, `y1`, spherical_*, hankel*, derivatives; zeros, Airy, Struve, Kelvin last (P4) | `fn-special-kv` etc.; arm: the recurrence direction | series |
| 10 | A11 + E6 GP kernels and Matern (after C19b) | `gaussian_process/gp_stationary_cells.mojo`; `metrics.pairwise_kernels`'s body for PairwiseKernel; kv from C19b | RationalQuadratic, ExpSineSquared, DotProduct, Exponentiation, PairwiseKernel, CompoundKernel; Matern general nu and nu=inf; multi-output y and n_targets; GPC's optimizer | cases of GaussianProcessRegressor's test; arm per new cell | prob |
| 11 | C3 linalg: matrix equations (after C1) | Bartels-Stewart on C1's Schur; tsa's Lyapunov path folded onto it | `solve_sylvester`, `solve_continuous_lyapunov`, `solve_discrete_lyapunov`, `solve_continuous_are`, `solve_discrete_are` | `fn-linalg-solve-sylvester` etc.; arm: the back substitution's order | decomposition |
| 12 | C2 linalg: matrix functions (after C1) | C1's Schur + `gemm/linalg_fn_entry.mojo` expm; SPD sqrtm on eigh | `logm`, `sqrtm`, `funm` (named functions only), `signm`, `fractional_matrix_power`, `cosm`, `sinm`, `tanm`, `coshm`, `sinhm`, `tanhm`, `expm_frechet`, `expm_cond` | `fn-linalg-<name>`; arm: the Pade degree | decomposition |
| 13 | C13a stats: descriptive, correlation, distances | `x_prep/stats_measures_entry.mojo` (describe, pearsonr, kendalltau) | `skew`, `kurtosis`, `moment`, `mode`, `gmean`, `hmean`, `pmean`, `tmean`... `trim_mean`, `variation`, `median_abs_deviation`, `gstd`, `zmap`, `gzscore`, `sigmaclip`, `expectile`, `lmoment`, `linregress`, `theilslopes`, `siegelslopes`, `pointbiserialr`, `weightedtau`, `somersd`, `chatterjeexi`, `entropy` (SciPy's form beside metrics.entropy: two references, one body), `differential_entropy`, `wasserstein_distance`, `energy_distance`, `percentileofscore`, `scoreatpercentile`, `binned_statistic*`, `cumfreq`, `relfreq`, `ecdf`, circular statistics, `bayes_mvs`, `sobol_indices`, `stats.logrank` (on logrank_test's body) | cases of `stats.describe`'s test; `fn-stats-<name>`; arm: the third-moment power | metricsfn |
| 14 | C16 integrate: quadrature (after C19c for Gauss nodes) | `signal/fn_entry.mojo` trapezoid / simpson; NEW Gauss-Kronrod over an ops-program integrand | `quad`, `quad_vec`, `dblquad`, `tplquad`, `nquad`, `fixed_quad`, `tanhsinh`, `cubature`, `nsum`, `lebedev_rule`, `romb`, `newton_cotes`, `cumulative_simpson`, `qmc_quad` (on resample.monte_carlo_integrate) | `fn-integrate-quad`; arm: the Kronrod error estimate | series |
| 15 | C18 csgraph completion | `x_neighbors/graph_fn_entry.mojo` (Dijkstra, BFS); `optimize/optimize_fn_entry.mojo` linear_sum_assignment (imported, not edited) | `shortest_path(method='BF','J')` and `bellman_ford`, `johnson`, `yen`, `NegativeCycleError` text; `floyd_warshall` under its own name; traversals; `maximum_flow`, `maximum_bipartite_matching`, `min_weight_full_bipartite_matching`, `reverse_cuthill_mckee`, `structural_rank`, conversions, `reconstruct_path`, `construct_dist_matrix` | cases of shortest_path's test (negative weight, negative cycle refusal); arm: the relaxation compare | decomposition |
| 16 | C10 stats: more continuous families (after C9 in core/special_tails_entry.mojo) | C9's location-scale scaffold over the gamma, beta and normal bodies; i0/i1 for vonmises | the 27 common families of the table row, the noncentral and skewed ones, `studentized_range`; the ~70 rare families last (P4) | one test per family from SciPy's docstring values; arm per family body | metricsfn |
| 17 | C11 stats: multivariate distributions | `cholesky/estimator.mojo`; `x_cluster/bodies.mojo` gauss_q_cell (GaussianMixture's log-density); RandomStream | `multivariate_normal` (pdf, logpdf, cdf by Genz, rvs, entropy), `multivariate_t`, `dirichlet`, `wishart`, `invwishart`, `matrix_normal`, `multinomial`, `vonmises_fisher` | `fn-stats-multivariate-normal`; arm: the Mahalanobis fold | metricsfn |
| 18 | C4 linalg: structured and banded | `cholesky/estimator.mojo` (banded compile-time variant), `decomposition/tridiag_fn_entry.mojo`, `x_fft/fn_entry.mojo` (circulant) | `solve_banded`, `solveh_banded`, `cholesky_banded`, `cho_solve_banded`, `eig_banded`, `eigvals_banded`, `solve_toeplitz` (NEW Levinson), `matmul_toeplitz`, `solve_circulant`, `pinvh`, `clarkson_woodruff_transform`, the special-matrix constructors and predicates (P4) | `fn-linalg-<name>`; arm: Levinson's reflection sign | decomposition |
| 19 | C7 optimize: global (after C6 in functions/optimize.json) | RandomStream + the ops-program objective evaluated in batches on the device; C5 for the local polish | `differential_evolution`, `dual_annealing`, `basinhopping`, `shgo`, `direct`, `brute` | `fn-optimize-<name>` (seeded, rosenbrock); arm: the mutation's scale | stats |
| 20 | C8 optimize: LP, MILP, assignment (after C7) | `optimize/optimize_fn_entry.mojo` simplex / PDLP | `linprog(method='highs'...)`: SciPy's names mapped to our methods or implemented, SciPy's default; `milp`; `quadratic_assignment`; `optimize.isotonic_regression` on the isotonic body (two references) | cases of linprog's test; `fn-optimize-milp`; arm: the branching rule | stats |

### Then (signal, special, interpolation, images, spatial, fft, hierarchy, scikit-learn gaps)

| # | Task | Body it extends | Names | Verify / arm | Unit |
|---|---|---|---|---|---|
| 21 | C19a special: gamma family, error family, integrals, elementary | `core/special_scalar.mojo`, `core/special_d64.mojo` | the C19a names of the table (gamma, betaln, comb, erfinv, erfcx, expi, owens_t, lambertw, cbrt, sinc, boxcox family, kl_div, huber, ...) | `fn-special-<name>`; arms per body | series (special) / metricsfn (tails) |
| 22 | C19c special: orthogonal polynomials, Legendre, hypergeometric, elliptic | `x_fft/sht_plan.mojo:54` Legendre recurrence; Golub-Welsch on `decomposition/tridiag_fn_entry.mojo` | `eval_*`, `roots_*`, `legendre_p*`, `sph_harm_y*`, `hyp0f1`, `hyp1f1`, `hyp2f1`, `hyperu`, Carlson and Legendre elliptic integrals | `fn-special-<name>`; RealSHT's test keeps its body | series |
| 23 | C20a signal: peaks, smoothing, resampling, convolution names | `signal/sig_body.mojo`, `signal/fn_entry.mojo` convolve, `x_fft` | `find_peaks`, `peak_prominences`, `peak_widths`, `argrel*`, `find_peaks_cwt`, `savgol_filter`, `savgol_coeffs`, `medfilt`, `medfilt2d`, `order_filter`, `wiener`, `hilbert`, `hilbert2`, `envelope`, `decimate`, `resample`, `fftconvolve`, `oaconvolve`, `convolve2d`, `correlate2d`, `deconvolve`, `correlation_lags`, `coherence`, `ShortTimeFFT`, `lfiltic`, waveforms, the per-window names of signal.windows (P4) | `fn-signal-<name>`; arms per body | series |
| 24 | C20b signal: design and response (after C1 for roots, after C19c for ellipk) | `signal/design.mojo` | `ellip`, `bessel`, `iirfilter`, `iirdesign`, the `*ord` functions, `iirnotch`, `iirpeak`, `iircomb`, `firwin2`, `firls`, `remez`, `kaiserord`, `minimum_phase`, `bilinear*`, `lp2*`, `tf2zpk`, `tf2sos`, `sos2zpk`, state-space conversions, `freqz*`, `freqs*`, `group_delay`, the LTI classes and simulations | `fn-signal-<name>` | series |
| 25 | C21 fft: DCT, DST, FFTLog, chirp-z | `x_fft/fft_body.mojo` plan | `dct`, `idct`, `dctn`, `idctn`, `dst`, `idst`, `dstn`, `idstn`, `fht`, `ifht`, `fhtoffset`, `hfft2`, `hfftn`, `ihfft2`, `ihfftn`, `next_fast_len`, `prev_fast_len`, `czt`, `zoom_fft` | `fn-fft-dct` etc.; arm: a twiddle index | series |
| 26 | C22a ndimage: filters and geometry | `image/` (the Gaussian of `image/image_plan.mojo:124`, `image/resample_body.mojo`) | `gaussian_filter(1d)`, `uniform_filter(1d)`, `convolve(1d)`, `correlate(1d)`, `sobel`, `prewitt`, `laplace`, `gaussian_laplace`, `gaussian_gradient_magnitude`, rank filters, `shift`, `rotate`, `fourier_*`; `ndimage.zoom`, `map_coordinates`, `spline_filter(1d)`, `affine_transform` under SciPy's module on the image/medimg bodies (an interface item for Andrew: part c) | `fn-ndimage-<name>`; arm per filter | series |
| 27 | C22b ndimage: morphology and measurements | `medimg/fn_entry.mojo` (binary morphology, label, the surface-distance EDT) | grey morphology, tophats, `distance_transform_edt/cdt/bf`, `binary_hit_or_miss`, `binary_propagation`, structure helpers, `find_objects`, the per-label statistics, `value_indices`, `watershed_ift` | `fn-ndimage-<name>` | series |
| 28 | C23 interpolate | `x_prep/transform.mojo:35` interp; SplineTransformer's de Boor (x_prep); `image.map_coordinates`; kernel matrices for RBF | `interp1d`, the B-spline family, `CubicSpline`, `PchipInterpolator`, `Akima1DInterpolator`, `PPoly`, `BPoly`, the FITPACK objects, polynomial interpolators, `RegularGridInterpolator`, `interpn`, `RBFInterpolator`, `griddata` and the ND interpolators (after C24) | `fn-interpolate-<name>`; arm: de Boor's knot index | prep (to confirm with `capi_split.py plan`, part d) |
| 29 | C24 spatial | `x_neighbors/spatial_exact.mojo` (exact predicates); the exact k-NN of neighbors/; `astro/astro_fn_entry.mojo` quaternions; distance_cells.mojo | `KDTree`, `cKDTree` (one body with A8's BallTree / KDTree), `ConvexHull`, `Delaunay`, `Voronoi`, `SphericalVoronoi`, `HalfspaceIntersection`, `tsearch`, `distance_matrix`, `minkowski_distance(_p)`, `procrustes`, `geometric_slerp`, `directed_hausdorff`, `transform.Rotation`, `Slerp`, `RotationSpline`, `RigidTransform`, the 19 per-pair distance names and validators (P4) | `fn-spatial-<name>`; arm: the orientation predicate | stats |
| 30 | C25 cluster.hierarchy and vq | `hierarchy/linkage_fn_entry.mojo`; distance_cells.mojo; cluster.k_means | linkage on all 19 metrics, `optimal_ordering` / `optimal_leaf_ordering`, `cut_tree`, `fclusterdata`, `leaders`, `maxdists`, `maxinconsts`, `maxRstat`, validators, `vq.kmeans`, `kmeans2`, `vq`, `whiten` (two references) | cases of linkage's test; arm: the Lance-Williams update | cluster |
| 31 | A13 GraphicalLasso (w523) | covariance/run.mojo + the Lasso cell of solver/impl/cd*.mojo | GraphicalLasso, GraphicalLassoCV, graphical_lasso (written by lane w734, not run) | w523 3.2 | prep / stats |
| 32 | E2 linear: positive, precompute, dual (after C6) | solver/impl/cd*.mojo (cd_gram_rows), C6's nnls, minimize L-BFGS-B | the refused parameters of the E2 rows | cases of each estimator's test | linear |
| 33 | E4 ARPACK solvers and kernel_params (after C17) | C17's Lanczos; metrics.pairwise_kernels' body | the E4 rows | cases | decomposition / kernel |
| 34 | E1 trees: ccp_alpha, monotonic_cst, warm_start | xtrees/ split search, tree_ arrays | the E1 rows, `cost_complexity_pruning_path` | cases of the tree tests | trees |
| 35 | E3 SGD and MLP: early_stopping, average, warm_start | sgd/, mlp/ epoch loops | the E3 rows | cases | linear / nn |
| 36 | E5 neighbors: metric_params, KDE tolerances, OPTICS metrics | distance_cells.mojo (w, V, VI, p already there) | the E5 rows | cases | nbr / cluster |
| 37 | A8, A10, A12, A14, A15, A16, A9 (w523, unchanged) | as w523 3.1 / 3.2 name them | as there | as there | as there |
| 38 | E7 LDA/QDA covariance_estimator, NB force_alpha, sparse outputs, t-SNE / UMAP options | covariance/run.mojo; csgraph's CSR output form | the E7 rows | cases | prepsel / prep / cluster |
| 39 | C26 sparse arrays and file I/O (P4) | core/member_csr_input.mojo | the sparse constructors and `save_npz` / `load_npz` | forms rows | formats |
| 40 | A18-A25 (w523): utils, datasets | as w523 | as w523 | as w523 | as w523 |

Not planned (listed once, reasons in the table): plotting (SciPy plots, `dendrogram`, scikit-learn displays,
`plot_tree`), network downloads (`fetch_*`), Python class machinery (`rv_continuous`, the new distribution classes,
`LinearOperator`, `OptimizeResult`, `ClusterNode`, scikit-learn mixins and base classes, callbacks), configuration
(fft backends and workers, `special.errstate`), raw LAPACK/BLAS handles, warning classes, and functions that take a
Python callable and no saved program (`funm` with a callable): their named-function forms are planned where one exists.

## (c) Owed coverage and duplicates found while reading

### Served, not reached by any verify test (57 names, `~/mojolearn-evidence/w592/fn_not_reached.txt`)

Almost all are verify, diagnostic and configuration utilities (`verification.*` 20, `adapters.*` 5, `diagnostics.*`
3, `check`, `cite`, `conformance_*`, `gpu_arch*`, `numeric_profile*`, `resident_*`, `runtime_report`, `recipe`,
`vendor`, `set_numeric_mode`, `device_plan_log`). The computational ones owed a verify test:
- `linalg_fast.from_bf16`, `has_bf16`, `matmul_bf16`, `to_bf16`, `linalg.profile`, `linalg.require_identical`
  (bf16 is the `fast` route: a `fast` check, not an identical verify test);
- `metrics.check_scoring`, `metrics.get_scorer` (return scorer objects; a case calling the returned scorer);
- `models.verify_catalog_entry`, `ops.BatchSource.seal`.
Estimators with no verify reach (11): `CausalLM`, `CausalLMState`, `Checkpoint`, `GenerationStream`, `GraphIR`,
`ImportedProgram`, `LanguageModelTrainer.from_checkpoint_bytes`, `TensorInfo`, `make_column_transformer`,
`make_pipeline`, `make_union` (the three make_* are constructors whose bodies Pipeline / ColumnTransformer /
FeatureUnion tests run: covered under "No duplicates"; the others are owed a case).

### Served, with no verify fault arm found by name (`~/mojolearn-evidence/w592/fn_no_arm.txt`: 481 of 711)

Computational functions of the SciPy-like modules without an arm (each is owed one arm per body, or its tests added
to the arm of the body it shares):
- `fft.*`: all 18; `integrate.*`: all 3; `signal.*`: 40 of 43 (lfilter, filtfilt, sosfilt... design, spectral,
  wavelets; only three have arms); `image.*`: all 7; `medimg.*`: 20 of 21.
- `linalg.solve`, `lstsq`, `lu_factor`, `lu_solve`, `expm`, `expm_multiply` (the Cholesky, inverse, determinant,
  polar, eigh, qr and svd tests have arms).
- `special.erfc` (armed through `identity.special.f32-erfc`: the name match misses it), `betainccinv`,
  `gammainccinv`, `chdtrc`, `chdtri`, `fdtri`, `stdtrit`, `ndtri`, `expit`, `logit`, `log_expit`, `softplus`, `entr`,
  `expm1`, `log1p`, `i0`.
- `stats.<dist>`: 30 of 36 (only the six cdf have arms); `stats.ttest_*`, `mannwhitneyu`, `wilcoxon`, `ranksums`,
  `ks_2samp`, `rankdata`, `multipletests`, `false_discovery_control` (armed as `fn-stats-fdr`: name mismatch).
- `cluster.hierarchy.*`: all 5; `cluster.*` functions: 13; `sparse.csgraph.connected_components`;
  `optimize.linprog`, `solve_qp`, `linear_sum_assignment`.
- The scikit-learn function forms `preprocessing.*` (10), `covariance.*` (7), `decomposition.*` (6), `manifold.*`
  (5), `model_selection.*` (11), `inspection.*`, `neighbors.*` (3): these share the estimator's body, so each is owed
  only its verify test name added to the estimator's arm row in `coverage_sabotage.tsv` ("one body, one arm").
- Outside the references' modules: `astro.*` (28), `mcrisk.*` (20), `neuralops.*` (15), `conformal.*` (10),
  `causal.*` (9), `portfolio.*` (7), `survival.*` (7), `pde.*` (5), `chem.*` (6), `ecg.*` (6).

### Interface items noticed (listed for Andrew before any move: "No duplicates", a public-interface change)

1. `linalg.to_bf16`, `from_bf16`, `matmul_bf16` (functions/linalg.json:71, :89, :145) beside `linalg_fast.to_bf16`,
   `from_bf16`, `matmul_bf16` (functions/linalg_fast.json:19, :36, :53): two public names for one operation that
   differ in which route runs (the `fast` BF16 run on the GPU against the identical one). The file's note says their
   signatures differ; "No duplicates" says the difference becomes a parameter of the one name. To decide.
2. `scipy.ndimage` names live under `image` and `medimg` (12 names); `scipy.stats.bootstrap` / `permutation_test`
   under `resample`; `Sobol` / `Halton` at the top level (decided to move to `stats.qmc` in D.0, not yet done):
   a SciPy user does not find them where SciPy puts them. "Two references, two names, one body" allows the SciPy
   names on the same bodies where the current module follows another reference (MONAI for medimg).
3. `optimize.linprog`'s default `method='simplex'` differs from SciPy's `'highs'`, and `minimize`'s default is
   always 'L-BFGS-B' ("Parameters are what people expect": a different default must be in the docstring; read
   whether it is, functions/optimize.json:56, :97).

### Duplicates of bodies

The one-body defects w522 listed are folded: every lgamma and digamma copy it named now calls
`core/special_scalar.mojo` or `core/special_d64.mojo` (x_decomp/cells.mojo:240, :249; x_decomp/lda_owner.mojo:81;
signal/changepoint.mojo:39; x_cluster/bgmm_device.mojo:211, :216; core/tails64.mojo:74); the three distance-cell
bodies are one (neighbors/impl/distance/detail/distance_cells.mojo:10-30, x_cluster/bodies.mojo:330). New ones
found: none proven. Two to check are in part (d).

### Stale refusal tables

`src/mixture/NOT_IMPLEMENTED.tsv:3-11` lists covariance_type 'tied' / 'diag' / 'spherical', init_params
'k-means++' / 'random_from_data', n_init > 1, warm_start and means_init / weights_init / precisions_init as
refused; the schema serves every one (src/core/schema/mixture.json:41-46 spellings full/tied/diag/spherical;
init_params kmeans/random/k-means++/random_from_data; n_init, means_init, weights_init, precisions_init, warm_start
as values). The table misleads the next reader; its rows are owed an update to "served" (a docs edit in the mixture
family, not in this task's two files).

## (d) What reading could not decide, with the file to look at

1. Whether Ridge's `solver='sparse_cg'` and `'lsqr'` run a Krylov iteration or the closed form under those names
   (`src/x_linear/linear_fn_entry.mojo:186-200` and the ridge solve it calls): decides whether C17's CG has a first
   caller.
2. Whether `linalg.expm_multiply` and `linalg.norm` accept CSR input (`src/gemm/linalg_fn_entry.mojo`, their schema
   rows functions/linalg.json:408, :788).
3. Whether `metrics.entropy` (functions/metrics.json:916) has SciPy's `stats.entropy(pk, qk, base, axis)` contract or
   another reference's; C13a's "two references, one body" depends on it.
4. Whether the 309 `refuse_unless_default` rows include parameters a later lane already serves under another
   spelling (the extraction keys on the row type; `~/mojolearn-evidence/w592/refused_params.tsv`, indentation-based
   estimator names: a few rows may be attributed to the neighbouring estimator).
5. Fault arms of native checks (`tools/identity_lanes/*.checks`, 14 files) protect bodies by check program, not by
   public name; a function counted "no arm" above may be protected by one. `tools/ops/native_fault_runner.py`
   `lane_arms` is the authority.
6. The unit for C23 (interpolate): x_prep's function rows sit in several units (`tools/ops/capi_units.json`;
   `x_prep/function_rows_order_stats.mojo` is in metricsfn). `tools/ops/capi_split.py plan` decides; the
   orchestrator runs it.
7. Whether the metrics classification functions still refuse multilabel-indicator targets
   (`src/metrics/NOT_IMPLEMENTED.tsv:18`) or the table is stale like mixture's (read the admission in
   `src/x_metrics/`).
8. The tree family's "not yet" rows (`src/xtrees/NOT_IMPLEMENTED.tsv:6-23`: min_weight_fraction_leaf,
   DecisionTreeRegressor sample_weight, Stacking / Calibrated sample_weight, CalibratedClassifierCV ensemble='auto',
   cv='prefit') against the schema rows of tree.json, ensemble_*.json: not each was checked.
9. SciPy's names were read from the module docstrings' listings; a name exported but not listed there (for example
   the per-window functions of `scipy.signal.windows`, which is its own submodule and was not listed) is not in the
   path count.
