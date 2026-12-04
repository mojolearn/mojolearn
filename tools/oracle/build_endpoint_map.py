#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write tools/oracle/endpoint_map.tsv: every public name of the pinned 0.9.1 API snapshot (the paper's 894,
tools/oracle/public_api_0.9.1.json, written by the paper repository's tools/snapshot_public_api.py) -> its kind,
where it is defined, its family (the paper's Table tab:scope rows), its reference library and function (or
"none: <reason>" with the invariant check that replaces a reference), the native entry its call reaches, the
oracle status, and the follow-up lane group (lane oracle-framework, 2026-12-04).

    python3 -I tools/oracle/build_endpoint_map.py [--check] [--groups N] [--jobs N]

Run with the repository's test environment (scikit-learn, SciPy and torch are introspected here, offline, to find a
reference by name; nothing is called). --check exits 1 when the TSV on disk differs from what it would write.

How a row is filled (static: the package is read with `ast`, never imported):
- defined_at: the file and line of the top-level `def` / `class` / assignment that defines the name (the submodule
  file first for `sub.name`; for a top-level name, the file named by its snapshot module, else the first non-door
  file that defines it).
- native_entry: the door callees in its body (a call whose callee is an upper-case name such as `_DOOR` / `CALL` /
  `_ENCODE_CALL`, or an attribute ending in `_call`, with its literal operation code), joined with the verification
  census's `native_entries` (python/mojolearn/_verification_endpoint_data.py) for the endpoints of the name.
- reference: the fixture's own reference where an oracle exists (checks/oracle_fixtures/<family>/*.oracle); else a
  library named in the docstring (scipy..., sklearn..., statsmodels, lifelines, scanpy, torch, ...); else a
  same-named scikit-learn estimator or function, a same-named SciPy function of the matching module, a same-named
  torch.nn / torch.optim class; else none, with the group's reason and invariant.
- oracle: `done` (a fixture file and a Mojo oracle check exist), `owed` (a reference exists, no fixture yet),
<<<<<<< HEAD
  `invariant` (no reference: the invariant column says what to check instead), `invariant-done` (a check names the
  endpoint on a `# oracle-invariant: mojolearn.<name>` line: checks/native_tests/oracle_*.mojo or
  tools/oracle/check_*.py).
- lane_group: the follow-up lanes' split, families packed into N groups (default 7) balanced by owed names; once the
  lanes are running (LANE_GROUPS, frozen 2026-12-04) a family keeps its group as its rows get done.
=======
  `invariant` (no reference: the invariant column says what to check instead), `invariant-done` (a Mojo oracle check
  carries the name's invariant: a `# oracle-invariant: <public name>` line in checks/native_tests/oracle_*.mojo).
- lane_group: the follow-up lanes' split, families packed into N groups (default 7) balanced by owed names; the
  split the lanes were briefed with is pinned (PINNED_GROUPS), so a family keeps its group as its rows turn done.
>>>>>>> origin/lane/oracle-G5

The files are independent units: the source files are parsed in a process pool sized by the host's cores.
"""
import ast
import csv
import importlib
import io
import json
import os
import pathlib
import re
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
PKG = ROOT / "python" / "mojolearn"
SNAPSHOT = ROOT / "tools" / "oracle" / "public_api_0.9.1.json"
OUT = ROOT / "tools" / "oracle" / "endpoint_map.tsv"
FIXTURES = ROOT / "checks" / "oracle_fixtures"
NATIVE_TESTS = ROOT / "checks" / "native_tests"
INVARIANT_MARK = re.compile(r"^#\s*oracle-invariant:\s*(mojolearn\.\S+)", re.M)

#: The follow-up lanes' split as they were briefed (the balance at lane oracle-framework's head, 2026-12-04; lane
#: oracle-G5): rebalancing on the owed count as rows turn done moved families between groups under running lanes,
#: so the briefed split is pinned. A family missing here falls back to the balance.
PINNED_GROUPS = {
    "astrodynamics and geodesy": "G6",
    "boosting": "G6",
    "chemistry": "G4",
    "clustering": "G4",
    "conformal prediction and Bayesian inference": "G1",
    "convolutional and graph networks": "G6",
    "custom models and runtime configuration": "G2",
    "decomposition and manifold": "G3",
    "geostatistics and random streams": "G2",
    "kernel methods and Gaussian processes": "G5",
    "language models and tokenization": "G4",
    "linear algebra and transforms": "G3",
    "linear models": "G6",
    "medical imaging": "G1",
    "metrics, model selection and data utilities": "G7",
    "mixed models and causal inference": "G4",
    "multi-GPU and mixed-vendor execution": "G1",
    "neighbors, density and search": "G7",
    "neural blocks and optimizers": "G2",
    "optimization and PDE solvers": "G7",
    "pharmacometrics": "G1",
    "preprocessing and probabilistic models": "G5",
    "quantitative finance": "G7",
    "saved models, import and verification": "G3",
    "signal processing": "G4",
    "single-cell and spatial omics": "G3",
    "state space and sequential Monte Carlo": "G5",
    "statistics and survival": "G5",
    "time series": "G6",
    "trees and ensembles": "G2",
}

# The paper's family rows (paper/gen_api_appendix.py of the paper repository, release 0.9.1), copied so this tool
# reads nothing outside this repository: the module a name loads from decides its group unless BY_NAME lists it.
FAMILIES = [
    "boosting", "trees and ensembles", "clustering", "neighbors, density and search", "linear models",
    "kernel methods and Gaussian processes", "decomposition and manifold", "time series",
    "preprocessing and probabilistic models", "statistics and survival", "pharmacometrics",
    "single-cell and spatial omics", "neural blocks and optimizers", "convolutional and graph networks",
    "language models and tokenization", "mixed models and causal inference",
    "conformal prediction and Bayesian inference", "state space and sequential Monte Carlo",
    "geostatistics and random streams", "optimization and PDE solvers", "chemistry", "medical imaging",
    "quantitative finance", "astrodynamics and geodesy", "linear algebra and transforms", "signal processing",
]
OTHER = ["metrics, model selection and data utilities", "saved models, import and verification",
         "multi-GPU and mixed-vendor execution", "custom models and runtime configuration"]
GROUPS = FAMILIES + OTHER
(BOOST, TREES, CLUSTER, NEIGH, LINEAR, KERNEL, DECOMP, SERIES, PREP, STATS, PHARM, OMICS, NEURAL, CNN, LM, MIXED,
 CONFORMAL, STATESPACE, GEOSTAT, OPTIM, CHEM, MEDIMG, FINANCE, ASTRO, LINALG, SIGNAL,
 UTIL, MODELS, MULTI, RUNTIME) = GROUPS
BY_MODULE = {
    ".ensemble": BOOST, "._gbdt_host": BOOST,
    "._expansion_trees": TREES, ".extratrees": TREES, ".randomforest": TREES, "._iforest_impl": TREES,
    "._forest_host": TREES,
    "._expansion_cluster": CLUSTER, "._hierarchy_impl": CLUSTER, ".mixture": CLUSTER, ".hdbscan": CLUSTER,
    ".cluster": CLUSTER, "._spectral_impl": CLUSTER,
    "._expansion_neighbors": NEIGH, "._expansion_ann": NEIGH, "._ivf_impl": NEIGH, ".neighbors": NEIGH,
    ".density": NEIGH,
    "._expansion_linear": LINEAR, "._solver_impl": LINEAR, ".linear_model": LINEAR,
    ".kernel_methods": KERNEL, "._gp_impl": KERNEL, "._gpc_impl": KERNEL, ".svm": KERNEL, "._svm_impl": KERNEL,
    "._expansion_decomp": DECOMP, ".decomposition": DECOMP, ".umap": DECOMP, ".manifold": DECOMP,
    "._arima_impl": SERIES, "._tsa_impl": SERIES,
    "._expansion_prep": PREP, ".preprocessing": PREP, ".resample": PREP,
    "._expansion_survival": STATS, "._expansion_stats": STATS, ".survx": STATS,
    ".pharmacometrics": PHARM, ".pharmadev": PHARM,
    "._expansion_sequence": NEURAL, ".training": NEURAL, ".neural_inference": NEURAL, "._mamba_impl": NEURAL,
    ".mamba": NEURAL, "._transformer_impl": NEURAL, ".transformer": NEURAL, ".embedding": NEURAL,
    ".neural_network": NEURAL,
    "._expansion_cnn": CNN, ".neuralops": CNN,
    "._byte_lm_impl": LM, "._byte_lm_config": LM, "._byte_lm_host": LM, ".language_model": LM, ".lm_corpus": LM,
    ".tokenizer": LM, ".models": LM,
    "._expansion_causal": MIXED, ".causal": MIXED, ".mixedmodels": MIXED,
    ".conformal": CONFORMAL, ".bayes": CONFORMAL,
    ".statespace": STATESPACE, "._expansion_seqmc": STATESPACE, ".seqmc": STATESPACE,
    ".geostat": GEOSTAT, "._expansion_randstreams": GEOSTAT, ".randstreams": GEOSTAT,
    ".optimize": OPTIM, ".pde": OPTIM,
    ".chem": CHEM,
    ".medimg": MEDIMG,
    ".mcrisk": FINANCE, ".portfolio": FINANCE,
    ".astro": ASTRO,
    "._cholesky_impl": LINALG, ".linalg": LINALG, ".linalg_fast": LINALG, ".fft": LINALG, "._signal_api": SIGNAL,
    ".signal": SIGNAL,
    ".metrics": UTIL, ".model_selection": UTIL, ".image": UTIL, ".exceptions": UTIL,
    "._host_common": MODELS, ".importers": MODELS, "._trees_import": MODELS, "._verify_check": MODELS,
    "._verify_recipe": MODELS, "._mode": MODELS,
    ".parallel_classical": MULTI, ".parallel_ensemble": MULTI, ".parallel_forecasting": MULTI,
    ".parallel_gaussian_process": MULTI, ".parallel_graph": MULTI, ".parallel_ivf": MULTI,
    ".parallel_model_selection": MULTI, ".parallel_neighbors": MULTI, ".parallel_neighbors_reference": MULTI,
    ".parallel_preprocessing": MULTI, ".parallel_training": MULTI, ".cross_vendor": MULTI,
    "core": RUNTIME, ".ops": RUNTIME, ".lowbit": RUNTIME,
}
BY_NAME = {}
for _group, _names in {
    BOOST: "AdaBoostClassifier AdaBoostRegressor DARTRegressor DARTClassifier",
    CLUSTER: "DBSCAN Louvain",
    KERNEL: "OneClassSVM PolynomialCountSketch AdditiveChi2Sampler SkewedChi2Sampler SVGP",
    DECOMP: "KernelPCA TSNE SpectralEmbedding",
    SERIES: "AutoARIMA STL VAR Theta OptimizedTheta DynamicTheta DynamicOptimizedTheta AutoTheta CrostonClassic "
            "CrostonOptimized CrostonSBA ETS DampedETS GARCH ProphetForecaster",
    PREP: "KNNImputer MinCovDet EllipticEnvelope",
    STATS: "ks_2samp logistic_inference rankdata woe_binning woe_transform select_features_by_iv scorecard_points "
           "scorecard_score population_stability_index characteristic_stability_index scorecard_ks",
    OMICS: "Scrublet Harmony SCVI Leiden PhenoGraph PAGA FlowSOM DiffusionMap rank_genes_groups spatial_neighbors "
           "spatial_autocorr ripley nhood_enrichment co_occurrence HighlyVariableGenes TotalCountNormalizer "
           "Log1pTransformer ClippedStandardScaler RegressOut ArcsinhTransformer shared_neighbors_graph "
           "manifold.diffusion_pseudotime",
    CNN: "UNet Conv3d ConvTranspose2d ConvTranspose3d Upsample AFNO2D",
    LM: "BpeTokenizer GPT2Tokenizer tokenizer LanguageModel",
    LINALG: "lu_factor lu_solve solve lstsq randomized_svd",
}.items():
    for _name in _names.split():
        BY_NAME[_name] = _group

# The reason and the invariant for a group whose names have no reference library.
NONE_BY_GROUP = {
    MODELS: ("I/O, import or verification tooling, no numerical reference",
             "save/load (or import) round trip leaves digest_ and predictions bit-equal"),
    MULTI: ("multi-device execution of a single-device estimator",
            "equals the single-device result of the same estimator on the same data"),
    RUNTIME: ("runtime configuration or composition plumbing",
              "set/get round trip; the ops are checked through the estimators that compose them"),
    LM: ("Mojolearn's own language model or tokenizer",
         "encode/decode round trip; fit-predict determinism and digest_ round trip"),
}
# References no docstring names and no same-named library function finds (the family lanes pin the exact call).
HAND_REF = {
    "bayes.rhat": "arviz.rhat (rank-normalized split R-hat)", "bayes.ess": "arviz.ess (bulk effective sample size)",
    "bayes.mcse": "arviz.mcse", "bayes.summary": "arviz.summary",
    "conformal.split_conformal_interval": "mapie SplitConformalRegressor (split conformal interval)",
    "conformal.split_conformal_set": "mapie SplitConformalClassifier (LAC prediction sets)",
    "conformal.cross_conformal_interval": "mapie CrossConformalRegressor (CV+ interval)",
    "conformal.conformalized_quantile_interval": "mapie ConformalizedQuantileRegressor",
    "conformal.SplitConformalRegressor": "mapie SplitConformalRegressor",
    "conformal.SplitConformalClassifier": "mapie SplitConformalClassifier",
    "conformal.CrossConformalRegressor": "mapie CrossConformalRegressor",
    "conformal.ConformalizedQuantileRegressor": "mapie ConformalizedQuantileRegressor",
    "conformal.regression_coverage_score": "mapie.metrics regression_coverage_score",
    "conformal.regression_mean_width_score": "mapie.metrics regression_mean_width_score",
    "conformal.classification_coverage_score": "mapie.metrics classification_coverage_score",
    "conformal.classification_mean_width_score": "mapie.metrics classification_mean_width_score",
    "linalg.to_bf16": "torch Tensor.to(torch.bfloat16) (round to nearest even)",
    "linalg.from_bf16": "torch Tensor.to(torch.float32) of a bfloat16 tensor",
    "linalg.matmul_bf16": "torch.matmul on bfloat16 operands with float32 accumulation",
    "linalg.quantize_int8": "torch.quantize_per_tensor(..., torch.qint8)",
    "linalg.dequantize_int8": "torch.dequantize of a qint8 tensor",
    "linalg.matmul_int8": "numpy.matmul of the int8 operands in int32 (exact)",
    "Cholesky": "scipy.linalg.cho_factor / cho_solve",
}
GENERIC_NONE = ("no same-named reference in scikit-learn, SciPy or torch and none named in the docstring",
                "the family lane picks one: round trip, conservation, symmetry, or a closed form on a small input")
LIBS = r"(scipy|sklearn|scikit-learn|statsmodels|lifelines|scanpy|squidpy|torch|xgboost|lightgbm|catboost|pymap3d" \
       r"|sksurv|scikit-survival|pykalman|prophet|statsforecast|hdbscan|umap|faiss|pynndescent|networkx|igraph" \
       r"|leidenalg|numpy|pandas|arch|rdkit|nlmixr|pkpdsim|pymc|numpyro|mapie|econml|causalml|pygam|gpytorch" \
       r"|simpleitk|monai|scikit-image|skimage|quantlib|cvxpy|pyportfolioopt|filterpy|particles|gstools|pykrige" \
       r"|tokenizers|transformers|opentsne|annoy|hnswlib|pomegranate|ruptures)"
DOC_REF = re.compile(r"``?((?:" + LIBS + r")(?:\.[A-Za-z_][A-Za-z0-9_]*)+)(?:\(\))?``?")
DOC_LIB = re.compile(r"\b(" + LIBS + r")\b")


# ---------------------------------------------------------------------------------------------------- source scan


def door_calls(node):
    """The door callees of a function or class body: upper-case callees and `*_call` attributes, with a literal
    first argument (the operation code) when there is one."""
    out = []
    for n in ast.walk(node):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        name = None
        if isinstance(f, ast.Name) and f.id.lstrip("_").isupper() and len(f.id.lstrip("_")) > 2:
            name = f.id
        elif isinstance(f, ast.Attribute) and (f.attr.endswith("_call") or f.attr.endswith("_CALL")):
            name = f.attr
        if name is None:
            continue
        if n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, (int, str)):
            name += f"({n.args[0].value!r})" if isinstance(n.args[0].value, str) else f"({n.args[0].value})"
        if name not in out:
            out.append(name)
    return out


def scan(path):
    """(relative path, {name: (kind, line, docstring, door calls)}) of one file's top-level definitions."""
    rel = str(path.relative_to(ROOT))
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return rel, {}
    defs = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs[n.name] = ("function", n.lineno, ast.get_docstring(n) or "", door_calls(n))
        elif isinstance(n, ast.ClassDef):
            defs[n.name] = ("class", n.lineno, ast.get_docstring(n) or "", door_calls(n))
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id not in defs:
                    kind = "constant" if isinstance(n.value, ast.Constant) else "alias"
                    defs[t.id] = (kind, n.lineno, "", [])
    module_doc = ast.get_docstring(tree) or ""
    defs["__module_doc__"] = ("module", 1, module_doc, [])
    return rel, defs


# ---------------------------------------------------------------------------------------------------- references


def reference_index():
    """Same-named references found by introspection (offline: nothing is called)."""
    idx = {}
    try:
        import sklearn
        from sklearn.utils import all_estimators
        for name, cls in all_estimators():
            idx.setdefault(("sk", name), f"scikit-learn {sklearn.__version__} {cls.__module__.split('._')[0]}.{name}")
        for mod in ("sklearn.metrics", "sklearn.model_selection", "sklearn.preprocessing", "sklearn.decomposition",
                    "sklearn.cluster", "sklearn.manifold", "sklearn.feature_selection", "sklearn.inspection",
                    "sklearn.metrics.pairwise", "sklearn.utils", "sklearn.neighbors", "sklearn.covariance"):
            m = importlib.import_module(mod)
            for name in getattr(m, "__all__", dir(m)):
                if not name.startswith("_"):
                    idx.setdefault(("sk", name), f"scikit-learn {sklearn.__version__} {mod}.{name}")
    except Exception as e:  # noqa: BLE001 - an environment without scikit-learn maps no sklearn name
        print(f"build_endpoint_map: scikit-learn unavailable ({e})", file=sys.stderr)
    try:
        import scipy
        for mod in ("stats", "signal", "fft", "linalg", "optimize", "special", "spatial.distance", "spatial",
                    "cluster.hierarchy", "integrate", "ndimage", "interpolate", "sparse.csgraph", "spatial.transform"):
            m = importlib.import_module("scipy." + mod)
            for name in getattr(m, "__all__", dir(m)):
                if not name.startswith("_"):
                    idx.setdefault(("sp", mod.split(".")[0], name), f"scipy {scipy.__version__} scipy.{mod}.{name}")
                    idx.setdefault(("sp", "*", name), f"scipy {scipy.__version__} scipy.{mod}.{name}")
    except Exception as e:  # noqa: BLE001
        print(f"build_endpoint_map: SciPy unavailable ({e})", file=sys.stderr)
    try:
        import torch
        for mod in ("torch.nn", "torch.optim", "torch.optim.lr_scheduler", "torch.nn.functional"):
            m = importlib.import_module(mod)
            for name in dir(m):
                if not name.startswith("_"):
                    idx.setdefault(("pt", name), f"torch {torch.__version__.split('+')[0]} {mod}.{name}")
    except Exception as e:  # noqa: BLE001
        print(f"build_endpoint_map: torch unavailable ({e})", file=sys.stderr)
    return idx


def fixture_refs():
    """endpoint -> (family, reference) of every pinned oracle fixture."""
    out = {}
    for path in sorted(FIXTURES.glob("*/*.oracle")):
        endpoint = ref = None
        for line in path.read_text().splitlines():
            if line.startswith("endpoint "):
                endpoint = line.split(" ", 1)[1]
            elif line.startswith("reference "):
                ref = line.split(" ", 1)[1]
            if endpoint and ref:
                break
        out[endpoint] = (path.parent.name, ref, str(path.relative_to(ROOT)))
    return out


INVARIANT_MARK = "# oracle-invariant: "


def invariant_marks():
    """public name -> the check file that names it on a `# oracle-invariant:` line."""
    out = {}
    files = sorted((ROOT / "checks" / "native_tests").glob("oracle_*.mojo"))
    files += sorted((ROOT / "tools" / "oracle").glob("check_*.py"))
    for path in files:
        for line in path.read_text().splitlines():
            line = line.strip()
            if line.startswith(INVARIANT_MARK):
                # one or more names, comma or space separated, with or without the `mojolearn.` prefix
                # (lanes oracle-G3 and oracle-G6 wrote both forms, 2026-12-04)
                for tok in line[len(INVARIANT_MARK):].replace(",", " ").split():
                    name = tok if tok.startswith("mojolearn.") else "mojolearn." + tok
                    out[name] = str(path.relative_to(ROOT))
    return out


# The follow-up lanes' groups as the lanes oracle-G1 .. oracle-G7 were briefed (2026-12-04): frozen so a family keeps
# its lane while its rows get done (the balance below is only for a family not listed here).
LANE_GROUPS = {
    "multi-GPU and mixed-vendor execution": "G1", "conformal prediction and Bayesian inference": "G1",
    "medical imaging": "G1", "pharmacometrics": "G1",
    "neural blocks and optimizers": "G2", "custom models and runtime configuration": "G2",
    "trees and ensembles": "G2", "geostatistics and random streams": "G2",
    "linear algebra and transforms": "G3", "decomposition and manifold": "G3", "single-cell and spatial omics": "G3",
    "saved models, import and verification": "G3",
    "language models and tokenization": "G4", "mixed models and causal inference": "G4", "signal processing": "G4",
    "clustering": "G4", "chemistry": "G4",
    "preprocessing and probabilistic models": "G5", "statistics and survival": "G5",
    "kernel methods and Gaussian processes": "G5", "state space and sequential Monte Carlo": "G5",
    "convolutional and graph networks": "G6", "boosting": "G6", "linear models": "G6", "time series": "G6",
    "astrodynamics and geodesy": "G6",
    "metrics, model selection and data utilities": "G7", "quantitative finance": "G7",
    "neighbors, density and search": "G7", "optimization and PDE solvers": "G7",
}


SUBMODULE_SCIPY = {"fft": "fft", "signal": "signal", "linalg": "linalg", "linalg_fast": "linalg",
                   "optimize": "optimize"}


def find_reference(entry, doc, idx):
    name = entry["name"]
    sub = entry.get("submodule")
    key = f"{sub}.{name}" if sub else name
    if key in HAND_REF:
        return HAND_REF[key], "family knowledge"
    m = DOC_REF.search(doc or "")
    if m:
        return m.group(1), "docstring"
    if ("sk", name) in idx:
        return idx[("sk", name)], "same name"
    if sub in SUBMODULE_SCIPY and ("sp", SUBMODULE_SCIPY[sub], name) in idx:
        return idx[("sp", SUBMODULE_SCIPY[sub], name)], "same name"
    if ("sp", "*", name) in idx and name.islower() and "_" in name:
        return idx[("sp", "*", name)], "same name"
    if ("pt", name) in idx and name[:1].isupper():
        return idx[("pt", name)], "same name"
    lib = DOC_LIB.search(doc or "")
    if lib and lib.group(1) not in ("numpy", "pandas"):
        return lib.group(1) + " (named in the docstring; the function to pin is the family lane's)", "docstring"
    return None, None


# ---------------------------------------------------------------------------------------------------- the map


def group_of(entry):
    key = f"{entry['submodule']}.{entry['name']}" if entry.get("submodule") else entry["name"]
    module = "." + entry["name"] if entry["module"] == "submodule" else entry["module"]
    if entry.get("submodule"):
        module = "." + entry["submodule"]
    return BY_NAME.get(key) or BY_MODULE.get(module) or BY_MODULE.get(entry["module"])


def invariant_marks():
    """public name -> the oracle check file that carries its invariant (`# oracle-invariant: <public name>`)."""
    out = {}
    for path in sorted(NATIVE_TESTS.glob("oracle_*.mojo")):
        for name in INVARIANT_MARK.findall(path.read_text()):
            out.setdefault(name, str(path.relative_to(ROOT)))
    return out


def census_entries():
    path = PKG / "_verification_endpoint_data.py"
    ns = {}
    exec(compile(path.read_text(), str(path), "exec"), ns)  # the shipped census: data only (base64 + zlib + json)
    out = {}
    for e in ns["DATA"]["endpoints"]:
        out.setdefault(e["public"], set()).update(e.get("native_entries") or [])
    return out


def balance(counts, n):
    """Families packed into n groups by owed names, largest first onto the lightest group (LPT)."""
    groups = [[0, []] for _ in range(n)]
    for fam, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        g = min(groups, key=lambda x: (x[0], len(x[1])))
        g[0] += c
        g[1].append(fam)
    order = sorted(groups, key=lambda x: -x[0])
    return {fam: f"G{k + 1}" for k, (_, fams) in enumerate(order) for fam in fams}, order


def build(n_groups, jobs):
    snap = json.loads(SNAPSHOT.read_text())
    files = sorted(p for p in PKG.rglob("*.py") if "tests" not in p.parts)
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        scanned = dict(pool.map(scan, files, chunksize=16))
    by_name = {}
    for rel, defs in scanned.items():
        for name, info in defs.items():
            by_name.setdefault(name, []).append((rel, info))
    idx = reference_index()
    fixtures = fixture_refs()
    marks = invariant_marks()
    census = census_entries()
    marks = invariant_marks()
    rows = []
    for e in snap["names"]:
        name, sub = e["name"], e.get("submodule")
        public = f"mojolearn.{sub}.{name}" if sub else f"mojolearn.{name}"
        group = group_of(e)
        # where it is defined
        defined, info = "", None
        if e["module"] == "submodule":
            for cand in (f"python/mojolearn/{name}.py", f"python/mojolearn/{name}/__init__.py"):
                if cand in scanned:
                    defined, info = cand + ":1", ("module", 1, scanned[cand]["__module_doc__"][2], [])
        else:
            prefer = []
            if sub:
                prefer = [f"python/mojolearn/{sub}.py", f"python/mojolearn/{sub}/__init__.py"]
            elif e["module"].startswith("."):
                prefer = [f"python/mojolearn/{e['module'][1:]}.py"]
            cands = by_name.get(name, [])
            pick = [c for c in cands if c[0] in prefer and c[1][0] != "alias"]
            pick = pick or [c for c in cands if c[1][0] in ("function", "class", "constant")
                            and "/_expansion_" not in c[0] and not c[0].endswith("__init__.py")]
            pick = pick or cands
            if pick:
                rel, info = sorted(pick, key=lambda c: (c[0] not in prefer, c[0]))[0]
                defined = f"{rel}:{info[1]}"
        kind = info[0] if info else ("module" if e["module"] == "submodule" else "unresolved")
        doc = info[2] if info else ""
        doors = list(info[3]) if info else []
        doors += sorted(x for x in census.get(public, ()) if x not in doors)
        native = ";".join(doors) if doors else ("-" if kind in ("module", "constant") else "unresolved")
        # the reference
        oracle, invariant = "owed", ""
        if public in fixtures:
            fam, ref, path = fixtures[public]
            reference, how, oracle = ref, "fixture", "done"
            native += f" [oracle: {path}]"
        else:
            reference, how = find_reference(e, doc, idx)
            if kind == "alias":
                reference, how, oracle = None, None, "invariant"
                invariant = "lists exactly the option values the native entry accepts"
                why = "a name table (accepted option values), no arithmetic"
            elif kind == "constant":
                reference, how, oracle = None, None, "invariant"
                invariant = "equals the standard value its comment cites"
                why = "a constant"
            elif kind == "module":
                reference, how, oracle = None, None, "invariant"
                invariant = "its public names are rows of their own"
                why = "a module, not a callable"
            elif reference is None:
                why, invariant = NONE_BY_GROUP.get(group, GENERIC_NONE)
                oracle = "invariant"
            if reference is None:
                reference = "none: " + why
<<<<<<< HEAD
            if public in marks:
=======
            if oracle == "invariant" and public in marks:
>>>>>>> origin/lane/oracle-G5
                oracle = "invariant-done"
                native += f" [invariant: {marks[public]}]"
        rows.append({"name": f"{sub}.{name}" if sub else name, "public": public, "kind": kind,
                     "family": group or "unassigned", "defined_at": defined or "unresolved",
                     "reference": reference, "reference_found_by": how or "-", "native_entry": native,
                     "oracle": oracle, "invariant": invariant or "-", "lane_group": ""})
    owed = {}
    for r in rows:
        if r["oracle"] not in ("done", "invariant-done"):
            owed[r["family"]] = owed.get(r["family"], 0) + 1
    assign, order = balance(owed, n_groups)
    if n_groups == 7:
<<<<<<< HEAD
        assign.update(LANE_GROUPS)
=======
        assign = {fam: PINNED_GROUPS.get(fam, g) for fam, g in assign.items()}
        pinned = {}
        for fam, c in owed.items():
            pinned.setdefault(assign[fam], [0, []])
            pinned[assign[fam]][0] += c
            pinned[assign[fam]][1].append(fam)
        order = [pinned.get(f"G{k + 1}", [0, []]) for k in range(n_groups)]
>>>>>>> origin/lane/oracle-G5
    for r in rows:
        r["lane_group"] = "done" if r["oracle"] in ("done", "invariant-done") else assign[r["family"]]
    return rows, order, snap


COLUMNS = ["name", "public", "kind", "family", "defined_at", "reference", "reference_found_by", "native_entry",
           "oracle", "invariant", "lane_group"]


def render(rows, snap):
    buf = io.StringIO()
    buf.write(f"# GENERATED by tools/oracle/build_endpoint_map.py from tools/oracle/public_api_0.9.1.json (release "
              f"{snap['release']}, {snap['head_commit'][:12]}, {len(rows)} names). Do not edit; rerun it.\n")
    w = csv.DictWriter(buf, COLUMNS, delimiter="\t", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: str(v).replace("\t", " ").replace("\n", " ") for k, v in r.items()})
    return buf.getvalue()


def main():
    argv = sys.argv[1:]
    n_groups = 7
    if "--groups" in argv:
        n_groups = int(argv[argv.index("--groups") + 1])
    jobs = int(argv[argv.index("--jobs") + 1]) if "--jobs" in argv else (os.cpu_count() or 1)
    rows, order, snap = build(n_groups, jobs)
    text = render(rows, snap)
    from collections import Counter
    status = Counter(r["oracle"] for r in rows)
    found = Counter(r["reference_found_by"] for r in rows)
    print(f"ENDPOINT-MAP names={len(rows)} oracle={dict(status)} reference_by={dict(found)} "
          f"unresolved_def={sum(r['defined_at'] == 'unresolved' for r in rows)} "
          f"unresolved_native={sum(r['native_entry'].startswith('unresolved') for r in rows)}")
    del order
    groups = {}
    for r in rows:
        if r["lane_group"] != "done":
            g = groups.setdefault(r["lane_group"], [0, []])
            g[0] += 1
            if r["family"] not in g[1]:
                g[1].append(r["family"])
    for key in sorted(groups):
        print(f"  {key} owed+invariant={groups[key][0]}: {', '.join(groups[key][1])}")
    if "--check" in argv:
        old = OUT.read_text() if OUT.exists() else ""
        if old != text:
            print("DIFFERS tools/oracle/endpoint_map.tsv")
            sys.exit(1)
        return
    OUT.write_text(text)
    print("WROTE tools/oracle/endpoint_map.tsv")


if __name__ == "__main__":
    main()
