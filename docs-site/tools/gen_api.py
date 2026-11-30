"""Write the API reference pages (api/*.rst) from the installed mojolearn's __all__.

Every public name lands on exactly one family page or is listed in api_exclude.txt
(broken, unverified or unfinished: not documented); an unassigned name fails the
build, so a release cannot ship a public name the reference silently leaves out.
Usage: python tools/gen_api.py   (from docs-site/, with the documented mojolearn installed)
"""
# cpu-route: documentation build tooling, never imported by the mojolearn runtime.
import pathlib
import sys

import mojolearn
from api_pages import write_pages

# (slug, title, intro, module prefixes, extra names). First match wins, in order.
FAMILIES = [
    ("runtime", "Runtime and numeric modes",
     "Process-wide numeric mode, device and backend queries.",
     ("mojolearn._backend", "mojolearn._numeric_profile"),
     {"set_numeric_mode", "numeric_mode", "runtime_report", "vendor", "gpu_arch", "gpu_arch_how", "__version__", "Array", "check",
      "recipe"}),
    ("boosting", "Gradient boosting", "Gradient-boosted decision trees: classification, regression and ranking losses.",
     ("mojolearn._gbdt_adapters", "mojolearn.gbdt"),
     {"GradientBoosting", "GradientBoostingClassifier", "GradientBoostingRegressor", "OrderedRMSE",
      "ExperimentalTwoLevelFeatureFreq"}),
    ("trees", "Forests and trees", "Random forests, Extra Trees, single trees, bagging, AdaBoost, isolation forests and saved-model tree inference.",
     # `mojolearn._trees`, `_linear`, `_svm`, `_neighbors`, `_ann`, `_cluster`, `_decomp`, `_manifold`: the
     # classes' own algorithm modules (`_trees_bagging`, `_linear_ridge`, ...; lane py-algo-a)
     ("mojolearn.randomforest", "mojolearn.extratrees", "mojolearn.ensemble", "mojolearn._expansion_trees",
      # `mojolearn._host_common`: the saved-model loaders host_model, host_predict, host_predict_proba
      "mojolearn._forest_host", "mojolearn._host_common", "mojolearn._trees"), {"IsolationForest", "HostGBDT"}),
    ("linear", "Linear models", "Least squares, regularized, robust, Bayesian and generalized linear models.",
     ("mojolearn.linear_model", "mojolearn._solver_impl", "mojolearn._expansion_linear", "mojolearn._linear"), set()),
    ("svm_kernels", "Support vector machines and kernel methods", "SVMs, kernel ridge and kernel approximations.",
     ("mojolearn.svm", "mojolearn._svm_impl", "mojolearn.kernel_methods", "mojolearn._svm"), set()),
    ("gaussian_process", "Gaussian processes", "Gaussian process regression and classification, with kernels.",
     ("mojolearn._gp_impl", "mojolearn._gpc_impl", "mojolearn.gaussian_process"), set()),
    ("neighbors", "Neighbors and vector search", "Exact neighbors, IVF, CAGRA and quantized indexes for vector search.",
     ("mojolearn.neighbors", "mojolearn._expansion_neighbors", "mojolearn._expansion_ann", "mojolearn.ivf",
      "mojolearn._neighbors", "mojolearn._ann"),
     {"IVFIndex", "DistributedIVFIndex"}),
    ("clustering", "Clustering and mixture models", "K-means and its variants, density and hierarchical clustering, spectral clustering and Gaussian mixtures.",
     ("mojolearn.cluster", "mojolearn.hdbscan", "mojolearn.mixture", "mojolearn._expansion_cluster",
      "mojolearn._spectral_impl", "mojolearn._hierarchy_impl", "mojolearn.kmeans", "mojolearn.dbscan", "mojolearn._cluster"),
     {"hdbscan", "mixture", "DBSCAN"}),
    ("decomposition", "Decomposition and manifold learning", "PCA, SVD, matrix factorizations and embeddings for visualization.",
     # `mojolearn._decomp`: the decomposition classes' own modules (`_decomp_ipca`, `_decomp_pls`, ...; lane py-algo-b3)
     ("mojolearn.decomposition", "mojolearn._expansion_decomp", "mojolearn._decomp", "mojolearn.umap", "mojolearn._umap_impl",
      "mojolearn.manifold", "mojolearn._manifold"),
     {"umap", "manifold"}),
    ("preprocessing", "Preprocessing", "Scalers, encoders, imputers and discretizers.",
     # `mojolearn._prep`: the prep classes' own modules (`_prep_robust`, `_prep_encode`, ...; lane py-algo-b)
     ("mojolearn.preprocessing", "mojolearn._expansion_prep", "mojolearn._prep"), {"preprocessing"}),
    ("density", "Density estimation", "Kernel density estimation.", ("mojolearn.density",), set()),
    ("time_series", "Time series", "ARIMA, exponential smoothing, decomposition and statistical forecasting models.",
     ("mojolearn._tsa_impl", "mojolearn._x_sequence_theta", "mojolearn._x_sequence_croston", "mojolearn._x_sequence_ets",
      "mojolearn._x_sequence_var", "mojolearn._x_sequence_stl", "mojolearn._x_sequence_prophet",
      "mojolearn._x_sequence_garch", "mojolearn._x_sequence_autoarima", "mojolearn.arima", "mojolearn._arima_impl"), set()),
    ("neural", "Neural networks", "Layers, blocks, inference sessions, trainers, optimizers and schedules.",
     # `mojolearn._cnn`: the CNN classes' own modules (`_cnn_layers`, `_cnn_classifier`, `_cnn_graph`; lane py-algo-b3)
     ("mojolearn._x_sequence_rnn", "mojolearn._x_sequence_mlp", "mojolearn._x_sequence_norm", "mojolearn._expansion_cnn",
      "mojolearn._cnn",
      "mojolearn.neural_inference", "mojolearn._mamba_impl", "mojolearn._transformer_impl", "mojolearn._samba_impl",
      "mojolearn.embedding", "mojolearn._x_sequence_moe", "mojolearn._training_impl", "mojolearn._x_sequence_optim",
      "mojolearn._x_sequence_sched", "mojolearn.training", "mojolearn.neural_network", "mojolearn.mamba",
      "mojolearn.transformer", "mojolearn._mlp_impl",
      # the 3-D and transposed convolutions, Upsample and AFNO2D; the U-Net; the scVI model
      "mojolearn._x_sequence_layers", "mojolearn._x_sequence_unet", "mojolearn._scvi"),
     {"embedding", "training", "neural_network", "mamba", "transformer"}),
    ("autograd", "Build your own model",
     "Sequential models and the operation session: compose and train your own algorithms on the native autograd engine.",
     ("mojolearn._x_sequence_model", "mojolearn.ops", "mojolearn.importers"),
     {"Sequential", "ops", "importers", "import_model"}),
    ("language_models", "Language models and tokenizers", "Language-model training and inference, checkpoints, tokenizers and corpora.",
     ("mojolearn._byte_lm", "mojolearn.tokenizer", "mojolearn.language_model", "mojolearn.lm_corpus", "mojolearn.models"),
     {"tokenizer", "language_model", "lm_corpus", "models"}),
    ("multi_gpu", "Multi-GPU and cross-vendor training", "Ordered multi-GPU training, model pools, offloading and partitioned workloads.",
     ("mojolearn.parallel", "mojolearn.cross_vendor"),
     {"parallel_classical", "parallel_ensemble", "parallel_forecasting", "parallel_gaussian_process",
      "parallel_graph", "parallel_ivf", "parallel_model_selection", "parallel_neighbors",
      "parallel_neighbors_reference", "parallel_preprocessing"}),
    ("evaluation", "Metrics, model selection and resampling", "Scores, cross-validation, bootstrap and permutation tests.",
     ("mojolearn.metrics", "mojolearn.model_selection", "mojolearn.resample"),
     {"metrics", "model_selection", "resample"}),
    ("statistics", "Statistical tests",
     "Rank, signed-rank and t tests, the two-sample Kolmogorov-Smirnov test, logistic-regression inference, "
     "multiple-testing corrections and the resampling methods of the tests.",
     ("mojolearn._stats",), {"ks_2samp", "logistic_inference", "rankdata"}),
    ("survival", "Survival analysis",
     "Kaplan-Meier estimates, log-rank tests, Cox proportional hazards regression and survival metrics.",
     ("mojolearn._survival",), set()),
    ("scorecards", "Credit scorecards",
     "Weight-of-evidence binning, information-value selection, scorecard points and scores, and stability indices.",
     (), {"woe_binning", "woe_transform", "select_features_by_iv", "scorecard_points", "scorecard_score",
          "population_stability_index", "characteristic_stability_index", "scorecard_ks"}),
    ("pharmacometrics", "Pharmacometrics",
     "Population nonlinear mixed-effects models, NONMEM control streams, dosing simulation, visual predictive "
     "checks and normalised prediction distribution errors.",
     ("mojolearn.pharmacometrics", "mojolearn._pmx"), {"pharmacometrics", "NonlinearMixedEffects"}),
    ("fft", "Fourier and spherical harmonic transforms",
     "Discrete Fourier transforms under the numpy.fft names, and real spherical harmonic transforms.",
     ("mojolearn.fft",), {"fft"}),
    ("image", "Image and volume resampling",
     "Resize, rescale and zoom images and volumes, spline interpolation, and resampling to a new voxel spacing.",
     ("mojolearn.image",), {"image"}),
    ("linalg", "Linear algebra", "GEMM, factorizations and low-bit weight storage.",
     ("mojolearn.linalg", "mojolearn.lowbit", "mojolearn.cholesky", "mojolearn._linalg"), {"linalg", "lowbit", "Cholesky", "matmul"}),
]


def family_of(name, obj):
    mod = getattr(obj, "__module__", "") or ""
    if isinstance(obj, type(sys)):
        mod = obj.__name__
    for slug, _, _, prefixes, extra in FAMILIES:
        if name in extra:
            return slug
    for slug, _, _, prefixes, extra in FAMILIES:
        if any(mod == p or mod.startswith(p + ".") or mod.startswith(p + "_") for p in prefixes):
            return slug
    return None


def main():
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
