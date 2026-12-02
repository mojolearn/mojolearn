# SPDX-License-Identifier: Apache-2.0
# THE GENERIC `check` LANES (lane vdv-check, 2026-11-24).
#
# `estimator.check(X)` (the 196 `.check` endpoints, every class that inherits `_mode.CheckMixin`) and the function
# `mojolearn.check` are ONE mechanism (`_check_both.check_estimator`): the same fitted model answers X on the GPU and
# on the CPU in this process, through the public `device=`, and the bits are compared. So they get one lane per
# family group, driven over every class of the public registry (`mojolearn.__all__`, `model_selection.__all__`,
# `models.__all__`): no per-class code and no per-class fixture. A class gets at most what its own declared estimator
# type picks (`_estimator_type`: the classifier labels or the regression target; a member estimator of that type for a
# meta-estimator whose constructor requires one; `random_state=0` where it has one).
#
# Per class and per side (the harness calls each lane once per side, `_lane_side()`), the lane:
#   1. builds the class through the device-bound view (so it is on the running side) and fits it on the bounded
#      generic fixture (64 rows, 4 non-negative features; positive regression target);
#   2. calls `est.check(X, method=...)`: the side's estimator answers, the other device's twin answers from the same
#      fitted state, and check compares (a forecaster whose predict takes the horizon `h` gets a fixed horizon as
#      its X, `_checks_generic_answer_input`);
#   3. digests THIS side's output digest (sides[<side>]["digest"]). The verdict is enforced, not digested: a
#      MISMATCH, a NOT RUN with a reason (a class that refuses device='cpu', two sides on one device, a model that
#      cannot cross), or an exception from check fails the cell naming every such class. On an installation without
#      a GPU the CPU side is the one digested and the GPU side is "not applicable"; the CPU column is therefore the
#      same digest on a CPU-only runner and on a GPU box.
# A class the generic fixture does not apply to (its constructor requires an argument the estimator type does not
# give or refuses the generic arguments with a TypeError, it has no fit taking rows, or its own fit raises on the
# fixture with words that do not name the device) is recorded, never skipped: its part is
# "n/a:generic-fixture:<ExceptionType>:<sha of the message without device words>" (a static reason reads
# "n/a:generic-fixture: <why>"), so only a failure that is the same on both sides is the same part in both columns;
# a one-sided or different failure is a digest difference. Read at the first recorded column and listed in
# docs/plans/verify_through_device/UNMAPPED.md. A class that starts or stops running moves its part.
#
# Sizes are correctness-check sizes (AGENTS.md part 4, bounded fixtures), never product dispatch rules. Each lane is an
# independent unit: it builds its own fixture slice and its own estimators and shares nothing mutable.
#
# tools/identity_break.py executes this file in ITS OWN namespace after every helper and registry exists
# (`_load_lane_fragments`): every lane name is literal, nothing existing is rebound, every helper is prefixed
# `_checks_generic_`.

#: THE GROUPS ARE generic.py's (lane untangle-lanes, 2026-12-02): one group per release family, by the exact door
#: (`_generic_DOOR_GROUP`, read through `_checks_generic_module_group`), so a class sits in the same group, and its
#: check lane in the same family, as its generic lanes. The regex copy that stood here is removed (it was the second
#: of two tables that had to be kept equal).
#: the public namespaces walked, top level first. `manifold` (lane verify-endpoints-1): DiffusionMap is public as
#: `mojolearn.manifold.DiffusionMap` only (not in `mojolearn.__all__`), so no namespace walked it; the other classes
#: of `manifold.__all__` are top-level ones, walked once under their first name. Lane coverage-audit-1 (2026-11-30)
#: added DiffusionMap to `mojolearn.__all__` (it was top-level in `_LAZY_NAMES` and documented): it is now walked at
#: the top level and `manifold` adds nothing; it stays for a future manifold-only class
_checks_generic_NAMESPACES = ("", "model_selection", "models", "manifold")
#: rows and features of the generic fixture
_checks_generic_ROWS = 64
_checks_generic_FEATURES = 4
#: THE TREES GROUP'S ENSEMBLE BOUND (lane slow-lanes-1, 2026-11-26): the same bound, for the same reason, as
#: generic.py `_generic_ENSEMBLE_BOUND` (read its comment: check-generic-trees was 54-85 s a verify unit and 539 s a
#: record lane at the classes' default sizes, GradientBoosting's 1000 iterations and the forests' 100 trees). check
#: answers the side's fitted model and its other-device twin from the same fitted state, so 8 members cross the
#: devices through the same predict, vote and sum kernels as 1000. A fit that refuses the bound runs again at the
#: class's own size. Each fragment runs in its own namespace, so the bound is spelled here too.
#: 3 MEMBERS AND 8 ITERATIONS (lane verify-speed-2, 2026-11-28): the same bounds as generic.py `_generic_BOUNDS`, for
#: the same reason (read its comment: on the 0.9.0 Apple record check-generic-trees was 59.6 s a cell at 8 members,
#: check-generic-linear 49.5, check-generic-neighbors 27.4, check-generic-decomp 17.4; 0.25-0.5 s on the CPU column).
#: check answers the side's fitted model and its other-device twin from the SAME fitted state, so a 3-member ensemble
#: and an 8-iteration fit cross the devices through the same predict, vote, sum and transform kernels as the class's
#: default sizes. Trees: n_estimators unset or above 3 -> 3; linear, decomp, neighbors: an int max_iter or n_iter
#: above 8 -> 8, an int n_init above 2 -> 2. A fit that refuses a bound runs again at the class's own size.
_checks_generic_ENSEMBLE_BOUND = 3
_checks_generic_ITER_BOUND = 8
_checks_generic_RESTART_BOUND = 2
#: group -> ((parameter, bound, an unset value is the class's default size and is bounded too), ...)
_checks_generic_ITERATION_PARAMS = (("max_iter", _checks_generic_ITER_BOUND, False),
                                    ("n_iter", _checks_generic_ITER_BOUND, False),
                                    ("n_init", _checks_generic_RESTART_BOUND, False))
_checks_generic_BOUNDS = {
    "trees": (("n_estimators", _checks_generic_ENSEMBLE_BOUND, True),),
    "linear": _checks_generic_ITERATION_PARAMS,
    # the kernel classes were in the linear group until the family split (lane untangle-lanes): the same bounds
    "kernel": _checks_generic_ITERATION_PARAMS,
    "decomp": _checks_generic_ITERATION_PARAMS,
    "neighbors": _checks_generic_ITERATION_PARAMS,
}


def _checks_generic_bound_ensemble(est, group):
    """Set `est`'s size parameters of `_checks_generic_BOUNDS[group]` that are above their bound (or, where the entry
    says so, unset) to the bound; returns {name: its own value} of those it set, to restore on a refusal."""
    bounds = _checks_generic_BOUNDS.get(group, ())
    if not bounds or not callable(getattr(est, "set_params", None)):
        return {}
    try:
        params = est.get_params(deep=False)
    except Exception:  # noqa: BLE001 -- a class without get_params keeps its own size
        return {}
    own, new = {}, {}
    for key, bound, unset_too in bounds:  # small-loop(the bounded size parameter names, at most three)
        if key not in params:
            continue
        value = params[key]
        if (value is None and unset_too) or (isinstance(value, (int, np.integer))
                                             and not isinstance(value, (bool, np.bool_)) and int(value) > bound):
            own[key] = value
            new[key] = bound
    if own:
        est.set_params(**new)
    return own


def _checks_generic_fixture(X, yc, yr):
    """The bounded generic fixture: non-negative rows (count, chi2 and NMF style classes accept them), the class
    labels, and a strictly positive regression target (Poisson, Gamma and Tweedie accept it)."""
    rows, cols = _checks_generic_ROWS, _checks_generic_FEATURES
    Xp = np.ascontiguousarray(np.abs(np.asarray(X[:rows, :cols], dtype=np.float32)))
    ycp = np.ascontiguousarray(np.asarray(yc[:rows]))
    yrp = np.ascontiguousarray(np.abs(np.asarray(yr[:rows], dtype=np.float32)) + np.float32(1.0))
    return Xp, ycp, yrp


#: THE CLASS RECIPES (lane arms-all-api-2, 2026-11-30): generic.py `_generic_recipe` (read its comment), spelled
#: here too because each fragment spells what it reads; keep the two tables equal. A class the bare fixture could not
#: fit was "n/a:generic-fixture" in every check-generic lane, so its `check` ran nowhere although the census
#: credited these lanes with it. The recipe's first fit argument, when it is an array, is the rows `check` answers.
def _checks_generic_recipe(name, Xp, ycp, yrp):
    """{"params": constructor keywords, "fit": fit arguments} for the class named `name`, or {}."""
    rows = Xp.shape[0]

    def affinity():
        d = np.zeros((rows, rows), dtype=np.float32)
        for j in range(Xp.shape[1]):  # small-loop(the fixture's four features)
            diff = (Xp[:, j][:, None] - Xp[:, j][None, :]).astype(np.float32)
            d = (d + diff * diff).astype(np.float32)
        # 1 / (1 + d), float32 (lane diverge-recipes-1, 2026-12-01; was exp(-d)): NumPy's exp is the platform's
        # (its SIMD tables differ between macOS arm64 and Linux x86), so the matrix, and the DiffusionMap,
        # Louvain and PageRank answers, differed by MACHINE on both sides (sides-diverge-1). An add and a divide
        # are correctly rounded everywhere: the same words on every host. Still symmetric, strictly positive,
        # 1 on the diagonal and decreasing in the distance. Bits change on every column (RECORD OWED).
        one = np.float32(1.0)
        return np.ascontiguousarray((one / (one + d)).astype(np.float32))

    def gram():
        # X'X + 4 I, float32, summed row by row in row order (lane diverge-recipes-1, 2026-12-01; was `Xp.T @ Xp`,
        # whose fold order is the host BLAS's: OpenBLAS on Linux, Accelerate on macOS). Elementwise products and
        # adds are correctly rounded, so every host builds the same words. Bits change (RECORD OWED).
        g = (np.float32(4.0) * np.eye(Xp.shape[1], dtype=np.float32)).astype(np.float32)
        for i in range(rows):  # small-loop(the fixture's 64 rows, a fixed fold order)
            g = (g + (Xp[i][:, None] * Xp[i][None, :]).astype(np.float32)).astype(np.float32)
        return np.ascontiguousarray(g)

    def series2():
        return np.ascontiguousarray(np.stack([yrp, yrp[::-1]], axis=1).astype(np.float32))

    def surv():
        # lane arms-e (2026-12-02): generic.py `_generic_recipe`'s surv(), the same structured (event, time) target
        y = np.zeros(rows, dtype=[("event", "?"), ("time", "<f8")])
        y["event"] = (np.arange(rows) % 4) != 3
        y["time"] = yrp.astype(np.float64)
        return y

    lists = {"n_lists": 2, "n_probes": 2}
    table = {
        "BayesianGaussianMixture": lambda: {"params": {"n_components": 2}},
        "CCA": lambda: {"params": {"n_components": 1}},
        "PLSCanonical": lambda: {"params": {"n_components": 1}},
        "GaussianRandomProjection": lambda: {"params": {"n_components": 2}},
        "SparseRandomProjection": lambda: {"params": {"n_components": 2}},
        "Scrublet": lambda: {"params": {"n_prin_comps": 2}},
        "FlowSOM": lambda: {"params": {"xdim": 3, "ydim": 3, "n_clusters": 3}},
        "SelfOrganizingMap": lambda: {"params": {"xdim": 3, "ydim": 3}},
        "SelectKBest": lambda: {"params": {"k": 2}, "fit": (Xp, ycp)},
        "IsotonicRegression": lambda: {"fit": (np.ascontiguousarray(Xp[:, :1]), yrp)},
        "MultiOutputRegressor": lambda: {"fit": (Xp, series2())},
        "MultiOutputClassifier": lambda: {"fit": (Xp, np.ascontiguousarray(np.stack([ycp, ycp[::-1]], axis=1)))},
        # "answer_needs" (lane smoke3-lanes-tests, 2026-11-30): RegressOut.transform(X, y=None) needs the covariates
        # of the rows it answers as y (bindings/prep_scprep_native_door.mojo refuses without them, rightly), and
        # `check` hands its method the rows only; this recipe made the fit succeed, so check then raised on both
        # sides (verify smoke of 4ee0bc99c7, L40S and Apple). Grepping every public transform / predict that takes
        # more than X: the others (PLS transform's y and Y, the recurrent predict's lengths, return_std) are optional
        # by meaning; RegressOut is the only one whose second argument is required with a None default.
        "RegressOut": lambda: {"fit": (Xp, np.ascontiguousarray(yrp[:, None])), "answer_needs": ("y",)},
        "DiffusionMap": lambda: {"fit": (affinity(),)},
        "Louvain": lambda: {"fit": (affinity(),)},
        "Leiden": lambda: {"fit": (affinity(),)},
        "PageRank": lambda: {"fit": (affinity(),)},
        "PAGA": lambda: {"fit": (affinity(), np.ascontiguousarray(np.arange(rows, dtype=np.int64) % 4))},
        "Cholesky": lambda: {"fit": (gram(),)},
        "IVFIndex": lambda: {"params": dict(lists)},
        "IVFSQIndex": lambda: {"params": dict(lists)},
        "IVFRaBitQIndex": lambda: {"params": dict(lists)},
        "IVFPQIndex": lambda: {"params": dict(lists, pq_dim=2, pq_bits=4)},
        "ExponentialSmoothing": lambda: {"params": {"endog": yrp.copy()}, "fit": ()},
        "STL": lambda: {"params": {"endog": yrp.copy(), "period": 4}, "fit": ()},
        "VAR": lambda: {"params": {"endog": series2()}, "fit": ()},
        "AutoARIMA": lambda: {"params": {"endog": yrp.copy()}, "fit": ()},
        "GridSearchCV": lambda: {"params": {"param_grid": {"alpha": [0.5, 1.0]}, "cv": 2}, "fit": (Xp, yrp)},
        "RandomizedSearchCV": lambda: {"params": {"param_distributions": {"alpha": [0.5, 1.0]}, "n_iter": 2,
                                                  "cv": 2, "random_state": 0}, "fit": (Xp, yrp)},
        "AlternatingLeastSquares": lambda: {"params": {"factors": 2, "iterations": 2, "random_state": 0},
                                            "fit": (Xp,)},
        "SparseCoder": lambda: {"params": {"dictionary": np.ascontiguousarray(Xp[:3])}},
        "KaplanMeierFitter": lambda: {"fit": (yrp,)},
        "MultiLabelBinarizer": lambda: {"fit": ([(0,), (1,), (0, 1)],)},
        # lane arms-e (2026-12-02): generic.py's survx recipes (read its comment). RandomSurvivalForest's check
        # compares predict; the AFT fitters have no predict or transform, so their check stays n/a by construction.
        # lane bugfix-f (2026-12-02): GaussianHMM at two hidden states (its default n_components=1 has a 1 x 1
        # transition matrix fixed at 1.0 and no posterior to split, so no fault in the transition or forward-backward
        # math could move its lanes: coverage-seqmc-hmm-cpu / -gpu); diagonal covariances, five Baum-Welch rounds.
        # The means start at evenly spaced fixture rows (no draw). Bits change on generic-*-seqmc (RECORD OWED).
        "GaussianHMM": lambda: {"params": {"n_components": 2, "n_iter": 5}},
        "RandomSurvivalForest": lambda: {"params": {"n_estimators": 8}, "fit": (Xp, surv())},
        "WeibullAFTFitter": lambda: {"fit": (Xp, yrp)},
        "ExponentialAFTFitter": lambda: {"fit": (Xp, yrp)},
        "LogNormalAFTFitter": lambda: {"fit": (Xp, yrp)},
        "LogLogisticAFTFitter": lambda: {"fit": (Xp, yrp)},
    }
    for recurrent in ("RNN", "LSTM", "GRU"):  # small-loop(the three recurrent cells): rows as 2 steps of 2 features
        table[recurrent + "Classifier"] = lambda: {"fit": (np.ascontiguousarray(Xp.reshape(rows, 2, 2)), ycp)}
        table[recurrent + "Regressor"] = lambda: {"fit": (np.ascontiguousarray(Xp.reshape(rows, 2, 2)), yrp)}
    table.update(_checks_generic_more_recipes(Xp, ycp, yrp))
    make = table.get(name)
    return make() if make is not None else {}


#: THE CHECK RECIPES OF THE CLASSES NO GENERIC FIT REACHED (lane arms-all-api-3, 2026-11-30): generic.py
#: `_generic_more_recipes` (read its comment; the r11 smoke's `no_lane_generic_not_run` endpoints), spelled here for
#: the classes that have `check`, plus the classes whose fit takes the series, not rows (ETS, DampedETS, GARCH,
#: LabelBinarizer: check-only, because the generic fixture's series path already fits them in generic.py) and the
#: classes whose answer is not predict / transform (MinCovDet.mahalanobis, KernelDensity.score_samples,
#: NearestNeighbors.kneighbors, RadiusNeighbors.radius_neighbors, CagraIndex.search, GARCH.forecast, the explainers'
#: shap_values, the neural blocks' forward), which check names through its `method=`. The keys "make", "use" and
#: "answer" mean what they mean there; "answer" is (method, the input check hands it). AutoARIMA keeps the
#: arms-all-api-2 recipe here (its check was not owed). NOT HERE, by design: Adam, AdamW, SGD (an optimizer's step
#: returns nothing for check to compare) and Harmony (check hands the rows only; its fit_transform needs `batch`).
def _checks_generic_more_recipes(Xp, ycp, yrp):
    """{class name: recipe maker} of `_checks_generic_recipe`'s second table (see the comment above)."""
    rows = Xp.shape[0]

    def fresh(a):
        return np.ascontiguousarray(np.array(a, dtype=np.float32, copy=True))

    def slab():
        return _seq(Xp, 2, 4, 32)

    def transformer_weights():
        shapes = {"input_layernorm.weight": (8,), "post_attention_layernorm.weight": (8,),
                  "q_proj.weight": (8, 8), "k_proj.weight": (4, 8), "v_proj.weight": (4, 8), "o_proj.weight": (8, 8),
                  "gate_proj.weight": (16, 8), "up_proj.weight": (16, 8), "down_proj.weight": (8, 16)}
        return _block_weights("generic-transformer", shapes,
                              near_one=("input_layernorm.weight", "post_attention_layernorm.weight"))

    def tree_model(ml):
        return ml.RandomForestRegressor(n_estimators=3, max_depth=3, random_state=0).fit(Xp, yrp)

    def imported():
        return _trees_import_cols(np.concatenate([Xp, Xp[:, :2]], axis=1))

    def codes():
        out = fresh(Xp)
        out[:, 0] = np.arange(rows) % 3
        out[:, 1] = (np.arange(rows) // 3) % 4
        return out

    def block(kind):
        return lambda: {"params": {"weights": _nn_endpoints_mamba_weights(kind, "generic-" + kind)}, "use": [],
                        "answer": ("forward", slab())}

    return {
        "Embedding": lambda: {"params": {"num_embeddings": 8, "embedding_dim": 4, "weight": fresh(Xp[:8])},
                              "use": [], "answer": ("forward", np.ascontiguousarray(
                                  (np.arange(rows, dtype=np.int64) * 3 % 8).reshape(8, 8)))},
        "TransformerBlock": lambda: {"params": {"weights": transformer_weights(), "n_heads": 2, "n_kv_heads": 1},
                                     "use": [], "answer": ("forward", _seq(Xp, 2, 4, 8))},
        "Mamba1Block": block("mamba1"),
        "Mamba2Block": block("mamba2"),
        "Mamba3Block": block("mamba3"),
        "CNNClassifier": lambda: {"params": {"input_shape": (1, 4, 4), "conv_channels": (2,), "max_iter": 2},
                                  "fit": (fresh(Xp).reshape(16, 1, 4, 4), np.ascontiguousarray(ycp[::4]))},
        "Sequential": lambda: {"make": lambda ml, ctor: ctor().linear(2).relu().linear(1).compile(
                                   loss="mse", optimizer="adam", lr=0.01),
                               "use": [("fit", (Xp, yrp), {"epochs": 1, "batch_size": 16, "seed": 0})],
                               "answer": ("predict", Xp)},
        "ProphetForecaster": lambda: {"params": {"n_changepoints": 4},
                                      "fit": (np.arange(rows, dtype=np.float64), yrp)},
        "ETS": lambda: {"fit": (yrp.copy(),)},
        "DampedETS": lambda: {"fit": (yrp.copy(),)},
        "GARCH": lambda: {"fit": (yrp.copy(),), "answer": ("forecast", 1)},
        "LabelBinarizer": lambda: {"fit": (np.ascontiguousarray(ycp),)},
        "MinCovDet": lambda: {"answer": ("mahalanobis", Xp)},
        "KernelDensity": lambda: {"answer": ("score_samples", Xp)},
        "NearestNeighbors": lambda: {"answer": ("kneighbors", Xp)},
        "RadiusNeighbors": lambda: {"answer": ("radius_neighbors", Xp)},
        "CagraIndex": lambda: {"answer": ("search", Xp)},
        "ExperimentalTwoLevelFeatureFreq": lambda: {"params": {"sources": [0, 1]}, "fit": (codes(), yrp)},
        "OrderedRMSE": lambda: {"use": [("fit", (Xp, yrp), {"permutation": np.arange(rows, dtype=np.int64)[::-1]
                                                           .copy()})],
                                "answer": ("predict", Xp)},
        # thresholds from the rows three times: 64 rows hold only 55 finite values a column and
        # `_trees_import_xgb` reads 100 (IndexError on the r13 smoke; lane arms-all-api-4, generic.py says more)
        "ImportedTreeModel": lambda: {"make": lambda ml, ctor: ctor(model_str=_trees_import_xgb(
                                          _trees_import_cols(np.concatenate(
                                              [np.concatenate([Xp, Xp[:, :2]], axis=1)] * 3)),
                                          "reg:squarederror", 0, 13)),
                                      "use": [], "answer": ("predict", imported())},
        "TreeExplainer": lambda: {"make": lambda ml, ctor: ctor(tree_model(ml), Xp[:16]), "use": [],
                                  "answer": ("shap_values", Xp[:8])},
        "KernelExplainer": lambda: {"make": lambda ml, ctor: ctor(tree_model(ml), Xp[:16], random_state=0),
                                    "use": [], "answer": ("shap_values", Xp[:4])},
        # The explainers' check crosses through their device twin (python/mojolearn/_trees_explainers.py
        # `_explainer_device_twin`), which moves the fitted model to the other side; a fitted model is queried where it
        # was fitted (core/function_device_fitted.mojo). Ridge does not declare `_mojolearn_device`, so a CPU twin would
        # hold the GPU-fitted Ridge and be refused: the permutation explainer explains the same small forest as the
        # kernel one (lane smoke4-recipes-1, 2026-12-01; r12 smoke: all three explainers NOT RUN, "has no save").
        "PermutationExplainer": lambda: {"make": lambda ml, ctor: ctor(tree_model(ml), Xp[:16], random_state=0),
                                         "use": [], "answer": ("shap_values", Xp[:4])},
    }


def _checks_generic_module_group(module):
    """The group of a module path: generic.py's `_generic_module_group` (one table for both fragments; resolved when
    a lane runs, after every fragment is loaded)."""
    return _generic_module_group(module)


def _checks_generic_group(cls):
    return _checks_generic_module_group(cls.__module__)


#: THE WALK LOADS ONLY ITS OWN GROUP (lane post090-vsplit-F, 2026-12-01): the same rule as generic.py
#: `_generic_walk` (read its comment; keep the two equal). A lane reads, and so imports, only the names of its group:
#: a top-level lazy name is in the group of its door module (a door of None is a submodule and is not read), an eager
#: top-level name in its class's defining module's group, a namespace in the group of its own name (its names that are
#: also top-level names are walked there). Moved: BayesianGaussianMixture linear -> cluster, CalibratedClassifierCV
#: linear -> trees, GCNConv and SAGEConv cluster -> sequence, SCVI other -> sequence, KernelPCA and TSNE decomp ->
#: neighbors, OneClassSVM linear -> neighbors, `models.*` other -> sequence. Bits change on those lanes (RECORD OWED).
def _checks_generic_walk(group):
    """[(namespace, public name, object)] of the public names of `group`, in walk order; only those are read."""
    import importlib
    import mojolearn
    lazy = getattr(mojolearn, "_LAZY_NAMES", {})
    top = set(getattr(mojolearn, "__all__", ()))
    out = []
    for where in _checks_generic_NAMESPACES:  # small-loop(the public namespaces, four)
        if where and _checks_generic_module_group(where) != group:
            continue
        space = importlib.import_module(f"mojolearn.{where}") if where else mojolearn
        for name in sorted(getattr(space, "__all__", ()) or ()):  # small-loop(the namespace's public names)
            if where:
                if name in top:
                    continue
                own = group
            elif name in lazy:
                door = lazy[name]
                if door is None:
                    continue
                own = _checks_generic_module_group(door)
            else:
                own = None
            if own is not None and own != group:
                continue
            try:
                obj = getattr(space, name)
            except Exception:  # noqa: BLE001 -- a name that does not resolve has no check to walk
                continue
            if own is None and (not isinstance(obj, type) or _checks_generic_group(obj) != group):
                continue
            out.append((where, name, obj))
    return out


def _checks_generic_classes(group):
    """(namespace, public name, class) of every public class with `check` of `group` (`_checks_generic_walk`), in
    name order; a class exported under two names is walked once, under its first name."""
    seen, found = set(), []
    for where, name, obj in _checks_generic_walk(group):  # small-loop(the group's public names)
        if not isinstance(obj, type) or obj in seen or not callable(getattr(obj, "check", None)):
            continue
        seen.add(obj)
        found.append((where, name, obj))
    return found


def _checks_generic_required(fn):
    """The parameter names `fn` requires (no default), after `self`; None when its signature cannot be read or takes
    `*args` (what it requires is then not written down)."""
    import inspect
    try:
        params = list(inspect.signature(fn).parameters.values())[1:]
    except (TypeError, ValueError):
        return None
    if any(p.kind is p.VAR_POSITIONAL for p in params):
        return None
    return [p.name for p in params
            if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]


#: ONLY THE MEMBERS ASKED FOR ARE BUILT (lane post090-vsplit-F, 2026-12-01). Both members were built for every
#: meta-estimator, so a lane that needed one (the prep group's feature eliminator, the searches of `other`, the
#: neighbors group's parallel driver) also built a depth-2 tree and loaded the trees family it does not test. The
#: members are unchanged (a LogisticRegression or Ridge first, a depth-2 tree second), so bits are unchanged. The trees
#: group keeps its linear members: its meta-estimators' DEFAULT members are linear models (CalibratedClassifierCV:
#: LinearSVC; Stacking's final_estimator: LogisticRegression or Ridge) and their meta schemas connect the estimators
#: binding (python/mojolearn/_native_trees_bridge.py `register_meta`), so the trees lanes test linear by design.
def _checks_generic_members(ml, kind, count=2):
    """`count` member estimators of the declared type, built through the view (so on the running side): a
    LogisticRegression or Ridge, then a depth-2 tree."""
    first = ml.LogisticRegression() if kind == "classifier" else ml.Ridge(alpha=1.0)
    if count < 2:
        return [first]
    # read through the view only when the tree is built: the read itself imports the trees door
    tree = ml.DecisionTreeClassifier if kind == "classifier" else ml.DecisionTreeRegressor
    return [first, tree(max_depth=2, random_state=0)]


def _checks_generic_build(ml, where, name, cls, recipe=None):
    """(estimator built through the view, None) or (None, why the generic fixture does not apply); `recipe`
    (`_checks_generic_recipe`) gives constructor keywords, required ones included; its "make" (lane arms-all-api-3)
    builds the object instead: f(ml, the class through the view)."""
    kind = getattr(cls, "_estimator_type", None)
    given = dict((recipe or {}).get("params") or {})
    make = (recipe or {}).get("make")
    kwargs = {}
    for param in (_checks_generic_required(cls.__init__) or ()) if make is None else ():
        if param in given:
            continue
        if param in ("estimator", "base_estimator"):
            kwargs[param] = _checks_generic_members(ml, kind, 1)[0]
        elif param == "estimators":
            first, second = _checks_generic_members(ml, kind, 2)
            kwargs[param] = [("a", first), ("b", second)]
        else:
            return None, f"its constructor requires {param}="
    kwargs.update(given)
    space = getattr(ml, where) if where else ml
    try:
        est = make(ml, getattr(space, name)) if make is not None else getattr(space, name)(**kwargs)
    except Exception as exc:  # noqa: BLE001 -- re-raised below unless it is the generic arguments' refusal
        if "device" in str(exc) or not (isinstance(exc, TypeError) or given or make is not None):
            raise    # the side itself refused (or the view's "takes no device="): a failure, never n/a
        # a TypeError, or (lane arms-all-api-2) any refusal of a recipe's keywords: the class's own n/a, the same on
        # both sides by construction
        return None, _checks_generic_na(exc)
    try:
        params = est.get_params(deep=False)
    except Exception:  # noqa: BLE001 -- a class without get_params keeps its own seed
        params = {}
    if "random_state" in params and params["random_state"] is None and callable(getattr(est, "set_params", None)):
        est.set_params(random_state=0)
    return est, None


def _checks_generic_fit_args(cls, Xp, ycp, yrp, recipe=None):
    """The fit arguments the declared type picks, or None when fit takes no rows; a recipe's own fit arguments
    (`()` for a fit that takes none) win."""
    fit = getattr(cls, "fit", None)
    if not callable(fit):
        return None
    if recipe and recipe.get("fit") is not None:
        return tuple(recipe["fit"])
    kind = getattr(cls, "_estimator_type", None)
    if kind == "classifier":
        return (Xp, ycp)
    if kind == "regressor":
        return (Xp, yrp)
    required = _checks_generic_required(fit)
    if required == []:
        return None
    return (Xp, ycp) if required and len(required) > 1 else (Xp,)


def _checks_generic_method(est):
    """The method check compares: predict or transform, else the refitting fit_predict / fit_transform."""
    for method in ("predict", "transform", "fit_predict", "fit_transform"):
        if callable(getattr(est, method, None)):
            return method
    return None


#: the forecast horizon handed to `check` for a forecaster whose `predict` takes `h` (an int), not rows
_checks_generic_HORIZON = 8


def _checks_generic_answer_input(est, method, Xp):
    """What `check` hands to `method`: the generic rows, except for a method whose first parameter is the forecast
    horizon `h`. The forecasters (AutoTheta and its variants, the Croston classes, ETS: `predict(self, h, X=None,
    level=None)`, documented "h : int  Forecast horizon") answer h steps ahead, not rows; `check` passes its X
    through to the method unchanged (`_check_both.check_estimator`), so their X is the horizon. Handing them the
    row matrix made predict refuse it as a setting ("forecast settings require native scalar metadata",
    bindings/xseq_forecast_native_door.mojo `_setting`): a wrong argument from this lane, not a product defect
    (FIX w3-fix-10-s1, 2026-11-25). Read from the signature, so no class is named."""
    import inspect
    try:
        params = list(inspect.signature(getattr(type(est), method)).parameters.values())[1:]
    except (TypeError, ValueError, AttributeError):
        return Xp
    if params and params[0].name == "h" and params[0].default is params[0].empty:
        return _checks_generic_HORIZON
    # A first parameter with an int default is a position, not rows: ARIMA's `predict(self, start=0, end=None,
    # exog=None)` documents "start : int, default 0  First index to predict"; handing it the row matrix made the
    # native door refuse it as a setting ("AutoARIMA numeric settings require native scalar values",
    # providers/python/autoarima_lifecycle_pyapi_door.mojo `_integer_object`). The lane hands the documented default
    # (every in-sample prediction of the fitted series). Harness defect (FIX w3-fix-13, 2026-11-25).
    if params and type(params[0].default) is int:
        return params[0].default
    return Xp


def _checks_generic_refit(est, args, use):
    """Fit `est` on `args`, or run a recipe's "use" calls in their order in place of fit (lane arms-all-api-3)."""
    if use is None:
        est.fit(*args)
        return
    for method, call_args, kwargs in use:  # driver-loop: over a recipe's one to three calls
        getattr(est, method)(*call_args, **kwargs)


def _checks_generic_words(exc):
    import re
    return re.sub(r"0x[0-9a-fA-F]+", "0x?", " ".join(str(exc).split()))[:160]


def _checks_generic_na(exc):
    """The n/a part of a class whose own constructor or fit raised on the generic fixture: a pure function of the
    exception type and its message with the device words removed, so the part is the same on both sides ONLY when
    both sides fail the same way; a one-sided or a different failure is a digest difference between the columns."""
    import hashlib
    import re
    words = re.sub(r"0x[0-9a-fA-F]+", "0x?", " ".join(str(exc).split()))
    words = re.sub(r"device\s*=\s*['\"]?\w*['\"]?", "", words)
    words = re.sub(r"\b(cpu|gpu|cuda|hip|metal|host|device)\b", "", words, flags=re.I)
    words = " ".join(words.split())
    return f"n/a:generic-fixture:{type(exc).__name__}:{hashlib.sha256(words.encode()).hexdigest()[:16]}"


def _checks_generic_side_part(result, side, label, failed):
    """This side's output digest from one check result, or None with the reason appended to `failed`."""
    from mojolearn import _check_both as cb
    sides = result.get("sides") or {}
    if result.get("ran"):
        if not result["verdict"]["match"]:
            failed.append(f"{label}: {cb.verdict_line(result['verdict'])}")
            return None
    elif not (side == "cpu" and result.get("gpu_side") == cb.NOT_APPLICABLE and "cpu" in sides):
        failed.append(f"{label}: NOT RUN: {result.get('reason')}"[:400])
        return None
    return _h(np.frombuffer(bytes.fromhex(sides[side]["digest"]), dtype=np.uint8))


def _checks_generic_run(ml, X, yc, yr, group):
    """Every class of `group`: build on this side, fit on the generic fixture, `check`, digest this side."""
    import contextlib
    import io
    side = _lane_side()
    Xp, ycp, yrp = _checks_generic_fixture(X, yc, yr)
    classes = _checks_generic_classes(group)
    if not classes and group not in _generic_EMPTY_OK:
        raise AssertionError(f"check-generic-{group}: the registry walk found no class with check in this group")
    # lane verify-light-1, 2026-11-28: the classes are dealt (`_spread`, anchor 0), each class built, fitted and
    # checked on the `base` cell and on one of the other eight cells per side, not on all nine: `check` is the
    # class's mechanism, not the fixture's pathology. `base` runs every class (lane verify-strength-1, 2026-11-28:
    # a base-only verify is the default depth; generic.py `_generic_run` says the same).
    run = _spread(classes, anchor=0)
    parts, failed = {}, []
    # WHERE A CELL'S TIME GOES (lane verify-speed-2, 2026-11-28): one stderr line a class, "# CHECK-CLASS <lane>
    # <class> <s>s", the build, fit and check of that class. check-generic-trees was 536 s a lane on the 0.9.0 Apple
    # record and 3 s on the CPU column, and no record said which classes cost it; the product lane on the Metal
    # per-call cost reads these lines. Only in a record chunk (RECORD_FROM_INSTALLED=1, tools/identity_wheel_record.py),
    # never in a user's verify. Not digested, not a part, outside every hash.
    import os
    import sys
    import time
    timed = None
    say = os.environ.get("RECORD_FROM_INSTALLED") == "1"
    for where, name, cls in run:  # driver-loop: over the public classes of one group, one bounded check each
        label = f"{where}.{name}" if where else name
        if say and timed is not None:
            print(f"# CHECK-CLASS check-generic-{group} {timed[0]} {time.perf_counter() - timed[1]:.3f}s",
                  file=sys.stderr, flush=True)
        timed = (label, time.perf_counter())
        recipe = _checks_generic_recipe(cls.__name__, Xp, ycp, yrp)
        rows = recipe["fit"][0] if recipe.get("fit") and isinstance(recipe["fit"][0], np.ndarray) else Xp
        try:
            est, why = _checks_generic_build(ml, where, name, cls, recipe)
        except Exception as exc:  # noqa: BLE001 -- a constructor that refuses the side is a failure, never n/a
            failed.append(f"{label}({side!r} side) raised {type(exc).__name__}: {_checks_generic_words(exc)}")
            continue
        # a recipe's "use" calls stand in for fit and its "answer" names the method and its input (lane arms-all-api-3)
        use, answer = recipe.get("use"), recipe.get("answer")
        if use is not None:
            args = () if est is not None else None
        else:
            args = _checks_generic_fit_args(cls, Xp, ycp, yrp, recipe) if est is not None else None
        if answer is not None and est is not None:
            method = answer[0] if callable(getattr(est, answer[0], None)) else None
        else:
            method = _checks_generic_method(est) if est is not None else None
        if est is not None and args is None:
            why = "its fit takes no rows"
        elif est is not None and method is None:
            why = "it has none of predict, transform, fit_predict, fit_transform"
        elif est is not None and len(_checks_generic_required(getattr(type(est), method, None)) or ()) > 1:
            # `check` hands its method the rows only (`_check_both.check_estimator`): a method that also requires
            # another argument (Harmony.fit_transform(X, batch), added by 172c968498) cannot be checked, the same on
            # both sides by construction (verify smoke 681314a2cc check-generic-cluster refused on it).
            why = (f"its {method} also requires "
                   f"{', '.join(_checks_generic_required(getattr(type(est), method))[1:])}, which check does not pass")
        elif est is not None and recipe.get("answer_needs"):
            # the same fact for a method whose extra argument has a None default but is required by meaning (the
            # recipe's "answer_needs"): static, the same on both sides by construction
            why = f"its {method} also requires {', '.join(recipe['answer_needs'])}, which check does not pass"
        elif est is not None:
            own = _checks_generic_bound_ensemble(est, group)
            try:
                try:
                    _checks_generic_refit(est, args, use)
                except Exception as exc:  # noqa: BLE001 -- the bounded fit refused: the class's own size, never n/a
                    if not own or "device" in str(exc):
                        raise
                    est.set_params(**own)
                    _checks_generic_refit(est, args, use)
            except Exception as exc:  # noqa: BLE001 -- the class's own fit on the generic fixture
                words = _checks_generic_words(exc)
                if "device" in words:
                    # a refusal of the side (device='cpu' not connected) is a failure of the cell, never n/a
                    failed.append(f"{label}.fit refused on the {side} side: {type(exc).__name__}: {words}")
                    continue
                why = _checks_generic_na(exc)
        if why is not None:
            # a raised exception is already its n/a part; a static reason (no fit, no method, a required argument)
            # is the same on both sides by construction
            parts[label] = why if why.startswith("n/a:") else "n/a:generic-fixture: " + why
            continue
        try:
            with contextlib.redirect_stdout(io.StringIO()):   # check prints its report; the digest is the record
                given = answer[1] if answer is not None else _checks_generic_answer_input(est, method, rows)
                result = est.check(given, method=method)
        except Exception as exc:  # noqa: BLE001 -- a failure of check, collected and raised below
            failed.append(f"{label}.check raised {type(exc).__name__}: {_checks_generic_words(exc)}")
            continue
        part = _checks_generic_side_part(result, side, label, failed)
        if part is not None:
            parts[label] = part
    if say and timed is not None:
        print(f"# CHECK-CLASS check-generic-{group} {timed[0]} {time.perf_counter() - timed[1]:.3f}s",
              file=sys.stderr, flush=True)
    if failed:
        raise AssertionError(f"check-generic-{group} ({side} side): " + "; ".join(failed))
    parts["classes"] = _h(np.asarray([len(classes)], dtype=np.int64))
    return _fit(parts)


@lane("check-generic-prep")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "prep")


@lane("check-generic-decomp")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "decomp")


@lane("check-generic-linear")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "linear")


@lane("check-generic-kernel")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "kernel")


@lane("check-generic-trees")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "trees")


@lane("check-generic-neighbors")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "neighbors")


@lane("check-generic-cluster")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "cluster")


@lane("check-generic-sequence")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "sequence")


@lane("check-generic-series")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "series")


@lane("check-generic-survival")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "survival")


@lane("check-generic-survx")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "survx")


@lane("check-generic-stats")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "stats")


@lane("check-generic-causal")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "causal")


@lane("check-generic-seqmc")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "seqmc")


@lane("check-generic-randstreams")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "randstreams")


@lane("check-generic-geostat")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "geostat")


@lane("check-generic-nlme")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "nlme")


@lane("check-generic-tokenizer")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "tokenizer")


@lane("check-generic-msel")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "msel")


@lane("check-generic-other")
def _(ml, X, yc, yr, Xh=None):
    return _checks_generic_run(ml, X, yc, yr, "other")


@lane("check-function")
def _(ml, X, yc, yr, Xh=None):
    """`mojolearn.check(estimator, X, fit=..., fit_both=True, max_rows=...)`: the function form, and the form the
    method does not reach: one estimator of the same class and parameters fitted on each device from scratch, on the
    first `max_rows` rows. Reached as `mojolearn.check` (a verification function: it runs both sides itself and takes
    no `device`); the estimator is built through the view, so it is on the running side."""
    import contextlib
    import io
    import mojolearn
    side = _lane_side()
    Xp, ycp, yrp = _checks_generic_fixture(X, yc, yr)
    est = ml.Ridge(alpha=1.0)
    with contextlib.redirect_stdout(io.StringIO()):
        result = mojolearn.check(est, Xp, fit=(Xp, yrp), fit_both=True, max_rows=48)
    failed = []
    part = _checks_generic_side_part(result, side, "Ridge fit_both", failed)
    if failed:
        raise AssertionError(f"check-function ({side} side): " + "; ".join(failed))
    return _fit(dict(ridge=part, rows=_h(np.asarray([result["fit_rows"], result["fit_rows_given"]], dtype=np.int64))))


_batch_decl("n/a:verification-check (the lane runs mojolearn's own GPU-against-CPU check per class; it has no "
            "out-of-sample probe of its own, and the batch part of each class is measured on that class's own lane)",
            "check-generic-prep", "check-generic-decomp", "check-generic-linear", "check-generic-kernel",
            "check-generic-trees", "check-generic-neighbors", "check-generic-cluster", "check-generic-sequence",
            "check-generic-series", "check-generic-survival", "check-generic-survx", "check-generic-stats",
            "check-generic-causal", "check-generic-seqmc", "check-generic-randstreams", "check-generic-geostat",
            "check-generic-nlme", "check-generic-tokenizer", "check-generic-msel", "check-generic-other",
            "check-function")
