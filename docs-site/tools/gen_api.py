"""Write the API reference pages (api/*.rst) from the documented package's __all__.

The documented package is the shipped Python adapter over the core's C library (`mojolearn_capi`, built from
`python_capi/` and generated from the manifest `src/capi/mojolearn_api.json`; the release publishes it as `mojolearn`).
The pages name it `mojolearn`. The old Python package is never imported.

Every public name lands on exactly one family page or is listed in api_exclude.txt
(broken, unverified or unfinished: not documented); an unassigned name fails the
build, so a release cannot ship a public name the reference silently leaves out.
Usage: python tools/gen_api.py   (from docs-site/, with the documented package installed)
"""
# Documentation build tooling, never imported by the product.
import json
import pathlib
import sys
import types

ADAPTER = "mojolearn_capi"   # the shipped adapter's import name until the release publishes it as `mojolearn`
DOCUMENTED = "mojolearn"     # the name the pages, autodoc and the guides use
_REPO = pathlib.Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"  # the Mojo sources (the import root)

# (slug, title, intro, public modules of the adapter, manifest families (capi/mojolearn_api.json "family"),
#  extra names). Extra names are matched first, over every family; then the public modules holding the object;
# then the estimator's manifest family. First match wins, in order.
FAMILIES = [
    ("runtime", "Runtime and numeric modes",
     "The loaded core library, its column (device, vendor, numeric mode), errors and the verification functions.",
     ("exceptions", "verification", "diagnostics"), (),
     {"set_numeric_mode", "numeric_mode", "runtime_report", "vendor", "gpu_arch", "gpu_arch_how", "__version__",
      "Array", "check", "recipe", "column", "core_version", "core_text", "estimator_names", "load_model",
      "LibraryError", "MojolearnError", "NotFittedError", "UndefinedMetricWarning", "exceptions", "UnsupportedModel",
      "GradcheckError", "numeric_profile", "set_numeric_profile", "numeric_profiles", "numeric_profile_measured",
      "digest", "check_verdict",
      "model_format", "from_framework", "RocmRuntimeConflict", "resident", "resident_stats", "cite",
      "DLPackTensor", "dlpack_lend"}),
    ("catalog", "Finding an operation",
     "Search the library's operations by words, read one's parameters, returns and example in your language, and see what is installed.",
     ("catalog",), (), set()),
    ("boosting", "Gradient boosting", "Gradient-boosted decision trees: classification, regression and ranking losses.",
     (), ("GBDT", "DART"),
     {"GradientBoosting", "GradientBoostingClassifier", "GradientBoostingRegressor", "OrderedRMSE",
      "ExperimentalTwoLevelFeatureFreq", "DARTRegressor", "DARTClassifier"}),
    ("trees", "Forests and trees", "Random forests, Extra Trees, single trees, bagging, AdaBoost, isolation forests and forests made from their arrays.",
     ("randomforest", "extratrees", "ensemble", "tree"), ("FOREST", "EXTRA_TREES", "ENSEMBLE", "TREE", "ISOLATION_FOREST", "EXPLAIN"),
     {"IsolationForest"}),
    ("linear", "Linear models", "Least squares, regularized, robust, Bayesian and generalized linear models.",
     ("linear_model", "isotonic", "mixedmodels"), ("LINEAR", "XLINEAR", "LOGISTIC", "SGD", "CD", "MIXEDMODELS"), set()),
    ("svm_kernels", "Support vector machines and kernel methods", "SVMs, kernel ridge and kernel approximations.",
     ("svm", "kernel_methods", "kernel_approximation", "kernel_ridge"),
     ("KERNEL_SVM", "LINEAR_SVM", "KERNEL_APPROX", "KERNEL_RIDGE"), set()),
    ("gaussian_process", "Gaussian processes", "Gaussian process regression and classification, with kernels.",
     ("gaussian_process",), ("GP",), set()),
    ("neighbors", "Neighbors and vector search", "Exact neighbors, IVF, CAGRA and quantized indexes for vector search.",
     ("neighbors", "semi_supervised"), ("NEIGHBORS", "XNEIGHBORS"),
     {"IVFIndex", "IVFPQIndex", "IVFSQIndex", "IVFRaBitQIndex", "CagraIndex", "refine", "knn_graph",
      "neighbors_graph"}),
    ("clustering", "Clustering and mixture models", "K-means and its variants, density and hierarchical clustering, spectral clustering and Gaussian mixtures.",
     ("cluster", "hdbscan", "mixture"), ("KMEANS", "XCLUSTER", "HDBSCAN", "HIERARCHY", "MIXTURE", "SPECTRAL", "GRAPH"),
     {"hdbscan", "mixture", "DBSCAN", "shared_neighbors_graph"}),
    ("graphs", "Graph algorithms", "Graph Laplacians, shortest paths, minimum spanning trees and connected components, with SciPy's names in sparse.csgraph.",
     ("sparse.csgraph", "utils.graph"), (), set()),
    ("decomposition", "Decomposition and manifold learning", "PCA, SVD, matrix factorizations and embeddings for visualization.",
     ("decomposition", "manifold", "umap", "cross_decomposition", "random_projection", "covariance"),
     ("DECOMPOSITION", "XDECOMP", "MANIFOLD", "TSNE", "PLS", "COVARIANCE", "SIGNAL_SPATIAL"),
     {"umap", "manifold", "randomized_svd", "sparse_encode", "johnson_lindenstrauss_min_dim"}),
    ("preprocessing", "Preprocessing", "Scalers, encoders, imputers, discretizers, pipelines and column transformers.",
     ("preprocessing", "impute", "feature_selection", "naive_bayes", "discriminant_analysis", "compose", "pipeline"),
     ("PREP", "SCALER", "SELECT", "NAIVE_BAYES", "DISCRIMINANT", "BIOMED"), {"preprocessing"}),
    ("datasets", "Sample data generators", "Classification, regression, clustering, manifold and matrix problems of any size, drawn from a seed.",
     ("datasets",), (), {"datasets"}),
    ("text_features", "Text feature extraction", "Count, TF-IDF and hashing vectorizers, feature hashing, feature mappings and their string helpers.",
     ("feature_extraction.text", "feature_extraction"), ("TEXT_FEATURES",), set()),
    ("density", "Density estimation", "Kernel density estimation.", ("density",), ("DENSITY",), {"KernelDensity"}),
    ("time_series", "Time series", "ARIMA, exponential smoothing, decomposition and statistical forecasting models.",
     (), ("FORECAST", "FORECAST_X", "FORECAST_SEQ"), set()),
    ("state_space", "State-space models and sequential Monte Carlo",
     "Kalman filters and smoothers, ensemble Kalman filters and the inversion of a model by an ensemble, unobserved-components models, "
     "hidden Markov models and particle filters.",
     ("statespace", "seqmc"), ("STATESPACE", "SEQMC"), set()),
    ("signal", "Signal processing",
     "Digital filters, spectral estimation, wavelets, change-point detection and ECG analysis.",
     ("signal", "ecg"), ("SIGNAL",), set()),
    ("neural", "Neural networks", "Layers, blocks, inference sessions, trainers, optimizers and schedules.",
     ("neural_network", "nn", "training", "mamba", "transformer", "embedding", "neuralops"),
     ("NN_LAYER", "NN_BLOCK", "NN_OPTIM", "NN_SCHEDULE", "NN_GENERATOR", "NN_SCVI", "MLP", "CNN", "SEQUENCE"),
     {"embedding", "training", "neural_network", "mamba", "transformer", "clip_grad_norm_", "cross_entropy",
      "layer_norm_forward", "layer_norm_backward", "UNet", "FNO"}),
    ("autograd", "Build your own model",
     "Sequential models and the operation session: compose and train your own algorithms on the native autograd engine.",
     ("ops", "importers"), ("NN_SESSION", "NN_SEQUENTIAL"),
     {"Sequential", "ops", "importers", "import_model"}),
    ("language_models", "Language models and tokenizers", "Language-model training and inference, checkpoints, tokenizers and corpora.",
     ("tokenizer", "language_model", "lm_corpus", "models"), ("LM_BYTE", "LM_CAUSAL", "LM_TOKENIZER"),
     {"tokenizer", "language_model", "lm_corpus", "models", "LanguageModel"}),
    # (the estimators' own `devices` parameter, and `devices=` of the resample functions and cross_val_score, are
    # documented on those names' pages; the deleted parallel_classical, parallel_forecasting,
    # parallel_gaussian_process, parallel_graph, parallel_model_selection and parallel_preprocessing modules are gone:
    # docs/TOMBSTONES.md; lane w540-p4: so are parallel_ensemble, parallel_ivf, parallel_neighbors and
    # parallel_neighbors_reference, whose classes are the forests', the neighbors estimators', KernelDensity's and
    # IVFIndex's own devices, and the PARALLEL family with them)
    ("multi_gpu", "Multi-GPU and cross-vendor training", "Ordered multi-GPU training, model pools, offloading and partitioned workloads.",
     ("parallel_training", "cross_vendor"), ("CROSS_VENDOR",),
     {"device_plan_log"}),
    # (audit w550-a7a: the modules inspection, permutation_importance and partial_dependence, and frozen,
    # FrozenEstimator, with the meta-estimators of multiclass and multioutput)
    ("evaluation", "Metrics, model selection and resampling", "Scores, cross-validation, bootstrap and permutation tests.",
     ("metrics", "model_selection", "resample", "calibration", "multiclass", "multioutput", "inspection", "frozen",
      "dummy"),
     ("SPLIT", "DUMMY"),
     {"metrics", "model_selection", "resample"}),
    # (lane w530-t14: the tests, rankdata and ks_2samp live in the module stats only, which the module tuple brings in)
    ("statistics", "Statistical tests",
     "Rank, signed-rank and t tests, one-way ANOVA and the other tests of several samples (Kruskal-Wallis, Friedman, "
     "Alexander-Govern, Levene, Bartlett, Fligner-Killeen), the chi-square, Fisher, Barnard and Boschloo tests of a "
     "contingency table, the binomial test, the Kolmogorov-Smirnov tests, the normality tests (Shapiro-Wilk, "
     "D'Agostino-Pearson, Jarque-Bera, Anderson-Darling), Pearson, Spearman and Kendall correlation, descriptive "
     "statistics (describe, sem, iqr, zscore, moments, k-statistics, geometric, harmonic and trimmed means, circular "
     "statistics, mode), regression lines (linregress, theilslopes, siegelslopes), frequencies, entropies, distances of "
     "distributions, ranks, logistic-regression inference, multiple-testing corrections and "
     "the resampling methods of the tests; the distribution functions (cdf, ppf, pdf, mean, interval, entropy, rvs and "
     "the others) of stats.norm, t, chi2, f, beta, gamma and 92 further continuous distributions, the fit and the log "
     "likelihood of each, and the functions of 18 discrete distributions from binom to zipfian, all under the "
     "scipy.stats names.",
     ("stats",), (), {"logistic_inference", "LogitInferenceResults", "rank_genes_groups",
              "kpss_test", "select_d"}),
    # lane w530-t20: numpy's plain-array order statistics and running sums (the top-level names of array_stats.json)
    ("arrays", "Quantiles, medians and running sums",
     "numpy's quantile, percentile and median (and their NaN-ignoring forms) and cumulative sums and products of plain "
     "arrays, with numpy's parameters and the same bits on the CPU and every GPU.",
     (), (), {"quantile", "percentile", "median", "nanquantile", "nanpercentile", "nanmedian", "cumsum", "cumprod"}),
    ("survival", "Survival analysis",
     "Kaplan-Meier estimates, log-rank tests, Cox proportional hazards regression, accelerated failure time models, "
     "competing risks, random survival forests and survival metrics.",
     ("survival", "survx"), ("SURVIVAL", "SURVX"),
     {"logrank_test", "multivariate_logrank_test", "concordance_index", "concordance_index_censored",
      "concordance_index_ipcw", "cumulative_dynamic_auc", "brier_score", "integrated_brier_score"}),
    ("bayes", "Bayesian inference",
     "Markov chain Monte Carlo samplers (random-walk Metropolis, Hamiltonian Monte Carlo, NUTS), built-in and "
     "user-defined models, and convergence diagnostics.",
     ("bayes",), ("BAYES",), set()),
    ("infer", "Variational inference",
     "Fits of a normal, a low-rank, a point or a distribution of your own to a Bayesian posterior by stochastic gradients, with "
     "NumPyro's names: SVI, the automatic guides, the losses, minibatches and predictions.",
     ("infer",), (), set()),
    ("causal", "Causal inference and uplift",
     "Propensity scores, inverse probability weighting, matching, doubly robust estimation, meta-learners, uplift and Qini "
     "curves, instrumental variables, difference in differences, event studies, synthetic control, double machine learning and "
     "causal forests.",
     ("causal",), ("CAUSAL",),
     {"compute_propensity_score", "trim_propensity", "overlap_diagnostics", "OverlapResult", "uplift_curve",
      "qini_curve", "perfect_uplift_curve", "perfect_qini_curve", "uplift_auc_score", "qini_auc_score"}),
    ("conformal", "Conformal prediction",
     "Split, cross and quantile conformal prediction intervals and sets, with coverage and width scores.",
     ("conformal",), ("CONFORMAL",), set()),
    ("geostat", "Geostatistics", "Empirical variograms, variogram models and kriging.",
     ("geostat",), ("GEOSTAT",), {"vario_estimate", "standard_bins"}),
    ("spatial", "Spatial statistics",
     "Spatial neighbor graphs, spatial autocorrelation, Ripley's functions, neighbourhood enrichment and "
     "co-occurrence.",
     (), (), {"spatial_neighbors", "spatial_autocorr", "ripley", "nhood_enrichment", "co_occurrence"}),
    ("finance", "Quantitative finance",
     "Option pricing and Greeks, Monte Carlo simulation, risk measures, copulas and portfolio optimization.",
     ("mcrisk", "portfolio"), ("COPULA",), set()),
    ("sde", "Stochastic differential equations",
     "Paths of an equation with a drift and a diffusion of your own, their gradients, and the Brownian paths behind them.",
     ("sde",), (), set()),
    ("kinetics", "Reaction networks and chemical kinetics",
     "What a network's stoichiometry conserves, its rate equations and the noise of its Langevin equation as programs, and its jump "
     "process by Gillespie's direct method, the next-reaction method and tau-leaping.",
     ("kinetics",), (), set()),
    ("dae", "Differential-algebraic equations",
     "Equations with an algebraic part, by BDF and Radau: consistent starts, events, dense output and gradients.",
     ("dae",), (), set()),
    ("dde", "Delay differential equations",
     "Solutions of an equation that reads its own past, with constant, time-dependent and state-dependent delays, and their "
     "gradients.",
     ("dde",), (), set()),
    ("cde", "Controlled differential equations",
     "Equations driven by a path made from an irregularly sampled series, their gradients, log-signatures over windows, and "
     "a ready model that classifies or regresses such series.",
     ("cde",), (), set()),
    ("mechanics", "Hamiltonian and Lagrangian mechanics",
     "Symplectic integration of an energy of your own, with gradients that keep every step or none, and neural networks that learn "
     "an energy or a Lagrangian from motion.",
     ("mechanics",), (), set()),
    ("fem", "Finite elements",
     "Meshes of intervals, triangles, quadrilaterals, tetrahedra and hexahedra, Lagrange elements, the assembly of mass, "
     "stiffness, advection, elasticity, source and boundary forms into sparse matrices and vectors, weak forms of your own with their "
     "Jacobians and Newton's method, error estimates, local refinement, mesh files, and gradients through all of it.",
     ("fem",), (), set()),
    ("cvxlayers", "Convex optimization layers",
     "Cone, quadratic and linear programs, constrained least squares and projections, solved in batches, whose solutions carry "
     "gradients in the program's own data.",
     ("cvxlayers",), (), set()),
    ("odr", "Orthogonal distance regression",
     "Fits of a model of your own to data with errors in both variables, explicit and implicit, with their uncertainties and "
     "gradients.",
     ("odr",), (), set()),
    ("control", "Control",
     "Regulators, Kalman filter gains, gramians and connections of linear systems, trajectory optimization over a plant and a "
     "cost of your own, linear and nonlinear model predictive control, and their gradients.",
     ("control",), (), set()),
    ("bayesopt", "Bayesian optimization",
     "Gaussian process surrogates, acquisition functions of one point and of a batch, their optimization, and an ask / tell loop for "
     "functions that are costly to evaluate.",
     ("bayesopt",), (), set()),
    ("rl", "Reinforcement learning",
     "Dynamic programming, tabular and deep agents (DQN, A2C, PPO, DDPG, TD3, SAC, analytic policy gradients), environments that are "
     "programs of your own, and returns, advantages and losses.",
     ("rl",), (), set()),
    ("bandits", "Bandits",
     "Policies that choose among arms and learn from what they earn, with and without contexts, the value of a policy from rounds "
     "another one chose in, and regret.",
     ("bandits",), (), set()),
    ("moo", "Multi-objective optimization",
     "Evolutionary searches for the best trade-offs of several objectives (NSGA-II, NSGA-III, SPEA2, R-NSGA-II, MOEA/D), non-dominated fronts, "
     "hypervolume and distance indicators, and scalarizations, with gradients.",
     ("moo",), (), set()),
    ("differentiate", "Numerical differentiation",
     "Derivatives, Jacobians and Hessians of a function of your own by finite differences with an error estimate, and a check of the "
     "gradient that automatic differentiation gives.",
     ("differentiate",), (), set()),
    ("sindy", "Identification of dynamics",
     "Sparse equations of motion from measured states: feature libraries, derivatives of data, sparse regressions, and the identified "
     "model as a program that solvers integrate and optimizers refine.",
     ("sindy",), (), set()),
    ("sensitivity", "Sensitivity, identifiability and experimental design",
     "Which inputs of a model its output depends on: samples for Sobol' indices, Morris' elementary effects, Fourier amplitude tests, "
     "derivative-based and moment-independent measures and two-level designs, their analyses with bootstrap intervals, and the "
     "values and slopes of a saved program at every row of a sample. And whether observations determine a model's parameters: Fisher "
     "information, the rank of the sensitivities, correlations, confidence regions and profile likelihoods; and which measurements "
     "would tell most about them: D-, A- and E-optimal choices of times and sensors, and the expected information gain.",
     ("sensitivity", "sensitivity.sample", "sensitivity.analyze", "sensitivity.design"), (), set()),
    ("dmd", "Dynamic mode decomposition",
     "Modes, frequencies and growth rates of a series of snapshots and forecasts from them: exact and projected, forward-backward, "
     "delayed, multi-resolution, compressed, randomized, sparse, optimal, with control and at uneven times. And reduced models: proper "
     "orthogonal decomposition, Galerkin projection, operator inference and the discrete empirical interpolation of a nonlinear term.",
     ("dmd",), (), set()),
    ("tensor", "Tensor decompositions",
     "CP, Tucker, tensor train and tensor ring decompositions, nonnegative and randomized ones, a low rank part and a sparse one, and "
     "the products of tensors with matrices that they are made of.",
     ("tensor",), (), set()),
    ("recsys", "Recommendation",
     "Items for users from what they bought, watched or rated: alternating least squares, ranking and logistic factors, ratings with "
     "biases, factorization machines, neighbors by cosine, TF-IDF and BM25, and the splits and measures that judge them.",
     ("recsys",), (), set()),
    ("streaming", "Learning from a stream",
     "Detectors of a change in a stream, a running quantile, Hoeffding trees that see each row once, adaptive random forests, online "
     "bagging and boosting, and the progressive validation of any estimator with a partial_fit.",
     ("streaming",), (), set()),
    ("manifoldopt", "Optimization over manifolds",
     "Spheres, orthonormal frames, subspaces, rotations, positive definite and low-rank matrices and their products, and the "
     "minimization of a cost of your own over their points, with gradients through the minimum.",
     ("manifoldopt",), (), set()),
    ("ot", "Optimal transport",
     "Exact and entropic transport plans and their costs, Sinkhorn divergences between point clouds, unbalanced and partial "
     "transport, barycenters, Gromov-Wasserstein, sliced distances and transport on a line, with gradients through each.",
     ("ot",), (), set()),
    ("tsml", "Machine learning on time series",
     "Dynamic time warping, soft-DTW and the global alignment kernel with their gradients, barycenters, clustering and neighbours under "
     "them, the convolution kernels of ROCKET, MiniROCKET and MultiROCKET, learned shapelets, and matrix profiles with motifs, "
     "discords, chains and snippets.",
     ("tsml",), (), set()),
    ("optimize", "Optimization and integration",
     "Quadratic programming, linear programming, smooth minimization, root finding, least squares, linear sum "
     "assignment, initial value and boundary value problems, the integration of functions and of sampled data, and "
     "interpolation: lines, splines, polynomials, grids and scattered points.",
     ("optimize", "optimize.elementwise", "integrate", "interpolate"), (), set()),
    ("random", "Random streams and quasi-random sequences",
     "Reproducible random streams and Sobol and Halton sequences.",
     ("randstreams",), ("RANDSTREAM",), set()),
    ("astro", "Astrodynamics and geodesy",
     "Quaternions, coordinate frames, geodesic distances and orbit propagation.",
     ("astro",), (), set()),
    ("chem", "Cheminformatics",
     "SMILES parsing, molecular fingerprints and descriptors, fingerprint similarity and neighbor search, "
     "clustering and diversity selection.",
     ("chem",), (),
     {"tanimoto_similarity", "minmax_similarity", "fingerprint_distances", "fingerprint_kneighbors",
      "fingerprint_radius_neighbors_graph"}),
    ("pde", "Partial differential equations",
     "Finite-difference and spectral solvers for the heat, advection, wave, shallow-water, Poisson and Burgers "
     "equations; differentiable simulations of fluids, gases, porous media and of species that react and diffuse; and the method of "
     "lines: an equation of your own, stated over its derivatives, as a program the integrators take.",
     ("pde",), (), set()),
    ("coupling", "Coupled problems",
     "Two solvers of your own that exchange what they write: explicit and implicit coupling with its acceleration, steps of each one's "
     "own, operator splitting, fields carried between meshes, and gradients through all of it.",
     ("coupling",), (), set()),
    ("scorecards", "Credit scorecards",
     "Weight-of-evidence binning, information-value selection, scorecard points and scores, and stability indices.",
     (), (), {"woe_binning", "woe_transform", "select_features_by_iv", "scorecard_points", "scorecard_score",
              "population_stability_index", "characteristic_stability_index", "scorecard_ks", "WoeBinningResult",
              "ScorecardPointsResult", "PSIResult", "CSIResult", "ScorecardKSResult"}),
    ("pharmacometrics", "Pharmacometrics",
     "Population nonlinear mixed-effects models, NONMEM control streams, dosing simulation, visual predictive "
     "checks and normalised prediction distribution errors; non-compartmental analysis, bioequivalence, "
     "dose-response models and physiologically based simulation.",
     ("pharmacometrics", "pharmadev"), ("NLME",), {"pharmacometrics", "NonlinearMixedEffects"}),
    ("fft", "Fourier and spherical harmonic transforms",
     "Discrete Fourier transforms under the numpy.fft names, and real spherical harmonic transforms; scipy.fftpack's "
     "names, its order of a real transform and its operators on periodic sequences.",
     ("fft", "fftpack"), ("FFT",), {"fft", "fftpack"}),
    ("distances", "Pairwise distances",
     "SciPy's cdist, pdist and squareform under scipy.spatial.distance's names; scikit-learn's pairwise_distances "
     "family, pairwise kernels and paired distances are in metrics.",
     ("spatial",), (), {"spatial"}),
    ("special", "Special functions",
     "The error function, the normal distribution, the gamma family, the distribution tails (incomplete gamma and "
     "beta, Student, chi-square, F), logistic, logarithm and entropy terms and I0 "
     "under the scipy.special names, as ufuncs over arrays of any rank.",
     ("special",), (), {"special"}),
    ("image", "Images, volumes and medical imaging",
     "Resize, rescale and zoom images and volumes, spline interpolation, and resampling to a new voxel spacing; "
     "segmentation metrics, connected components, morphology and registration; patches of images and graphs of their "
     "pixels.",
     ("image", "medimg", "feature_extraction.image"), ("IMAGE_FEATURES",), {"image"}),
    ("linalg", "Linear algebra",
     "GEMM, factorizations, iterative solvers and eigenvalues of sparse matrices, and low-bit weight storage.",
     ("linalg", "linalg.interpolative", "sparse.linalg", "lowbit"), ("CHOLESKY",),
     # lane w530-t6: lu_factor, lu_solve, solve and lstsq are linalg's own names now (the module carries them)
     {"linalg", "lowbit", "Cholesky", "matmul"}),
]


def adapter_module():
    """The shipped adapter (`mojolearn_capi`), or an installed `mojolearn` that IS the adapter (the release's name for
    it). The old Python package is refused by name, never imported in its place."""
    import importlib
    try:
        return importlib.import_module(ADAPTER)
    except ModuleNotFoundError as e:
        if e.name != ADAPTER:
            raise
    pkg = importlib.import_module(DOCUMENTED)
    if not hasattr(pkg, "core_version") or not hasattr(pkg, "column"):
        sys.exit("docs: the installed `mojolearn` is the old Python package; install the adapter over the C "
                 "library (python_capi/, import name `mojolearn_capi`, published as `mojolearn`)")
    return pkg


_DOC = []


def documented_package():
    """The adapter as the module `mojolearn` the pages document: the adapter itself when it is installed under that
    name, else a module named `mojolearn` holding the adapter's public names, with the adapter's submodules
    registered as `mojolearn.<module>` (so `.. autoclass:: mojolearn.KMeans` and `mojolearn.metrics` resolve).
    Made once per process."""
    if _DOC:
        return _DOC[0]
    pkg = adapter_module()
    if pkg.__name__ != DOCUMENTED:
        doc = types.ModuleType(DOCUMENTED, pkg.__doc__)
        skip = {"__name__", "__spec__", "__loader__", "__package__", "__path__", "__builtins__", "__cached__"}
        for k, v in vars(pkg).items():
            if k not in skip:
                doc.__dict__[k] = v
        sys.modules[DOCUMENTED] = doc
        prefix = pkg.__name__ + "."
        for name, mod in list(sys.modules.items()):
            if name.startswith(prefix):
                sys.modules[DOCUMENTED + "." + name[len(prefix):]] = mod
        pkg = doc
    _DOC.append(pkg)
    return pkg


_INDEX = []


def _index():
    """({id(obj): [public module, ...]}, {estimator: manifest family}), built once."""
    if _INDEX:
        return _INDEX[0]
    pkg = documented_package()
    holders = {}
    seen = set()

    def walk(mod, path):
        if id(mod) in seen:
            return
        seen.add(id(mod))
        for n in getattr(mod, "__all__", ()):
            obj = getattr(mod, n, None)
            if isinstance(obj, types.ModuleType):
                walk(obj, path + [n])
            elif path:
                holders.setdefault(id(obj), []).append(".".join(path))

    for n in pkg.__all__:
        obj = getattr(pkg, n, None)
        if isinstance(obj, types.ModuleType):
            walk(obj, [n])
    families = {}
    manifest = _SRC / "capi" / "mojolearn_api.json"
    if manifest.exists():
        for e in json.loads(manifest.read_text()).get("estimators", ()):
            if isinstance(e, dict) and e.get("name") and e.get("family"):
                families.setdefault(e["name"], e["family"])
    _INDEX.append((holders, families))
    return _INDEX[0]


def family_of(name, obj):
    if name.startswith("verify") or name.startswith("conformance_"):
        return "runtime"         # the verification functions (python -m mojolearn verify) beside the runtime
    for slug, _, _, _, _, extra in FAMILIES:
        if name in extra:
            return slug
    holders, families = _index()
    mods = [name] if isinstance(obj, types.ModuleType) else holders.get(id(obj), [])
    for slug, _, _, modules, _, _ in FAMILIES:
        if any(m == p or m.startswith(p + ".") for m in mods for p in modules):
            return slug
    fam = families.get(name)
    for slug, _, _, _, manifest_families, _ in FAMILIES:
        if fam and fam in manifest_families:
            return slug
    return None


def main():
    from api_pages import write_pages
    mojolearn = documented_package()
    root = pathlib.Path(__file__).resolve().parent.parent
    out = root / "api"
    excluded = {line.split("\t", 1)[0].strip() for line in (root / "api_exclude.txt").read_text().splitlines()
                if line.strip() and not line.startswith("#")}
    all_exclusions = excluded
    excluded = {e for e in excluded if "." not in e}
    # A bare name that is not public may still be a member name that conf.py skips on every class
    # (`training_digest_`, `check`): stale only when no public class has a member of that name.
    classes = [obj for obj in (getattr(mojolearn, n, None) for n in mojolearn.__all__) if isinstance(obj, type)]
    stale = {e for e in excluded - set(mojolearn.__all__)
             if not any(e in getattr(cls, "__dict__", {}) or any(e in vars(b) for b in cls.__mro__[1:])
                        for cls in classes)}
    if stale:
        sys.exit(f"gen_api: api_exclude.txt names that are not public: {sorted(stale)}")
    out.mkdir(exist_ok=True)
    pages = {slug: [] for slug, *_ in FAMILIES}
    missing = []
    for name in mojolearn.__all__:
        if name == "__version__" or name in excluded:
            continue
        obj = getattr(mojolearn, name)
        slug = family_of(name, obj)
        (pages[slug] if slug else missing).append(name)
    if missing:
        sys.exit(f"gen_api: public names with no API page: {missing}")
    write_pages(out / "generated", mojolearn, [name for names in pages.values() for name in names],
                all_exclusions)
    families = [f for f in FAMILIES if pages[f[0]]]  # a family with every name excluded gets no page
    for old in out.glob("*.rst"):
        old.unlink()
    for slug, title, intro, *_ in families:
        names = sorted(pages[slug], key=str.lower)
        body = [f".. Generated by tools/gen_api.py from mojolearn {mojolearn.__version__}. Do not edit.", "",
                title, "=" * len(title), "", intro, "", ".. currentmodule:: mojolearn", ""]
        if names:
            body += [".. autosummary::", "   :toctree: generated", "   :nosignatures:", ""]
            body += [f"   {n}" for n in names]
        if slug == "autograd" and "ops" in names:
            body += ["", "Session and program methods", "-" * len("Session and program methods"), "",
                     ".. autosummary::", "   :toctree: generated", "", "   ops.Session", "   ops.Program"]
        (out / f"{slug}.rst").write_text("\n".join(body) + "\n")
    index = ["API reference", "=============", "",
             f"Classes, functions and modules in Mojolearn {mojolearn.__version__}, grouped by family. "
             "Estimators follow the scikit-learn conventions (``fit``, ``predict``, ``transform``) "
             "unless their page says otherwise. Class pages give constructor and method signatures. "
             "Estimator docstrings describe fitted attributes.", "",
             "For a model built from layers, start with :class:`~mojolearn.Sequential`. "
             "For individual tensor operations and recorded graphs, see "
             ":class:`~mojolearn.ops.Session` and :class:`~mojolearn.ops.Program`.", "",
             ".. toctree::", "   :maxdepth: 1", ""]
    index += [f"   {slug}" for slug, *_ in families]
    (out / "index.rst").write_text("\n".join(index) + "\n")
    print("gen_api:", {s: len(v) for s, v in pages.items()})


if __name__ == "__main__":
    main()
