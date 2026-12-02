# SPDX-License-Identifier: Apache-2.0
# THE GENERIC MECHANISM LANES (lane vdv-cov-generic, 2026-11-24).
#
# Four mechanisms every public class shares get ONE lane each, split by family group into literal lanes so each lane
# is a light, independent unit (the verify workers run them across the box's cores). Each lane walks the public class
# registry (`mojolearn.__all__` and the `model_selection`, `models`, `training`, `tokenizer` namespaces): no per-class
# code and no per-class fixture. A class gets at most the fit recipe its own declared type picks (`_estimator_type`:
# the classifier labels or the regression target; rows only, or rows and labels, from its fit signature; a series
# when its fit takes `y` first; a member estimator of its type where its constructor requires one; `random_state=0`
# where it has one).
#
#   generic-params-<group>  get_params (shallow and deep), set_params to every parameter's own value and, for each
#                           numeric parameter, to a changed value read back and restored; the clone round trip (the
#                           class rebuilt through the view from its own get_params); every settable public property
#                           (and, where the class overrides __setattr__, every public instance attribute) set to its
#                           own value and read back; get_n_splits. Unfitted. Numeric values digest their bytes.
#   generic-attrs-<group>   after the bounded fit, every public fitted attribute (trailing `_`) and every public
#                           property, digested by name and value (and get_feature_names_out); a class the fixture does
#                           not fit has its properties read on the constructed object, as its own part.
#   generic-pickle-<group>  pickle round trip, copy.deepcopy and the clone refit of the fitted object on the side: each
#                           copy's digest_ and predict / transform answers must equal the original's (enforced), and
#                           the answers are digested.
#   generic-digest-<group>  digest_ and training_digest_ after the bounded fit; digest_ read twice must agree, and must
#                           not move across one predict / transform call (except the classes whose docstring says their
#                           digest moves as they are used).
#
# Per class and per side (the harness calls each lane once per side, `_lane_side()`), the class is built through the
# device-bound view, so it is on the running side. Every class keeps its own part (named `<namespace>.<Name>`) so a
# failure names the class. A class the generic fixture does not apply to (its constructor requires an argument the
# declared type does not give, it has no fit taking rows, or its own fit raises on the fixture with words that do not
# name the device) is recorded, never skipped: its part is "n/a:generic-fixture: <why>", read at the first recorded
# column and listed in docs/plans/verify_through_device/UNMAPPED.md. A class that starts or stops fitting moves its
# part. A refusal that names the device, or a broken round trip, fails the cell naming every such class.
#
# Names that hold timing, vendor, thread, backend, platform or file-system records are left out of the digests: they
# are not arithmetic and differ between boxes of one vendor column (AGENTS.md part 2, bits match across vendors).
#
# Sizes are correctness-check sizes (AGENTS.md part 4, bounded fixtures), never product dispatch rules. Each lane
# builds its own fixture slice and its own objects and shares nothing mutable with another lane.
#
# tools/identity_break.py executes this file in ITS OWN namespace after every helper and registry exists
# (`_load_lane_fragments`): every lane name is literal, nothing existing is rebound, every helper is prefixed
# `_generic_`.

#: ONE GROUP, ONE RELEASE FAMILY (lane untangle-lanes, 2026-12-02; docs/plans/VERIFY_FAMILY_SPLIT_2026-12-01.md,
#: batch F). A group was a regex over the door's name, and the regexes did not follow the release families
#: (bindings/release_families.json): `linear` held the kernel family's SVC, SVR, Gaussian processes and kernel methods
#: and the cluster family's DBSCAN and KernelDensity (".density" matched "density"), and `other` held every class no
#: regex matched: ARIMA and ExponentialSmoothing (series), AgglomerativeClustering, IVFIndex and DistributedIVFIndex
#: (cluster), UMAP (decomp), Cholesky, NonlinearMixedEffects (nlme), the byte LM classes (neural) and every class of
#: survival, survx, stats, causal, seqmc, randstreams, geostat, the tokenizer and model_selection. So a change to any
#: of those families re-recorded the four generic lanes of `other` (12 families) and of `linear`. Now a group is the
#: EXACT door (or namespace, or the defining module of an eager top-level name) and every group's classes run the
#: bindings of one release family (plus the families its classes use by design: a meta-estimator's linear and tree
#: members); the lanes' declarations are bindings/lane_tests/generic.json. A door this table does not name falls to
#: `other`, the catch-all group, whose lanes record on any change (they are not declared): add the door here.
#: tools/test_generic_groups.py checks, without importing the package, that every door of a public class in
#: `mojolearn._LAZY_NAMES` is named, and that checks_generic.py uses this table (it calls `_generic_module_group`).
#: Bits change: every group's lanes are new or hold another class set (RECORD OWED; none had a reference).
#: {door, namespace or defining module (last component): group}
_generic_DOOR_GROUP = {
    **dict.fromkeys(("_expansion_prep", "preprocessing"), "prep"),
    **dict.fromkeys(("_expansion_decomp", "decomposition", "umap", "manifold"), "decomp"),
    **dict.fromkeys(("_expansion_linear", "_solver_impl", "linear_model", "svm"), "linear"),
    **dict.fromkeys(("_svm_impl", "_gp_impl", "_gpc_impl", "kernel_methods", "_cholesky_impl"), "kernel"),
    **dict.fromkeys(("_expansion_trees", "_forest_host", "_gbdt_host", "_iforest_impl", "_trees_import", "ensemble",
                     "extratrees", "randomforest"), "trees"),
    **dict.fromkeys(("_expansion_neighbors", "_expansion_ann", "_ivf_impl", "neighbors", "parallel_ivf"), "neighbors"),
    **dict.fromkeys(("_expansion_cluster", "_hierarchy_impl", "_spectral_impl", "cluster", "hdbscan", "mixture",
                     "density"), "cluster"),
    **dict.fromkeys(("_expansion_sequence", "_expansion_cnn", "_mamba_impl", "_transformer_impl", "_byte_lm_config",
                     "_byte_lm_host", "_byte_lm_impl", "embedding", "language_model", "parallel_training", "training",
                     "importers", "models"), "sequence"),
    **dict.fromkeys(("_arima_impl", "_tsa_impl"), "series"),
    "_expansion_survival": "survival",
    "survx": "survx",
    "_expansion_stats": "stats",
    "_expansion_causal": "causal",
    "_expansion_seqmc": "seqmc",
    "_expansion_randstreams": "randstreams",
    "geostat": "geostat",
    **dict.fromkeys(("pharmacometrics", "_pmx_estimator"), "nlme"),
    "tokenizer": "tokenizer",
    "model_selection": "msel",
}
#: the groups whose lanes may find no class for a mechanism (a small family whose classes have no fit, no digest_ or
#: no check): such a lane records `classes` = 0 instead of failing. The seven groups that held classes for every
#: mechanism before the split, and kernel, keep the refusal: an empty walk there is a broken walk.
_generic_EMPTY_OK = frozenset(("series", "survival", "survx", "stats", "causal", "seqmc", "randstreams", "geostat",
                               "nlme", "tokenizer", "msel", "other"))
#: the public namespaces walked, top level first. `manifold` (lane verify-endpoints-1): DiffusionMap is public as
#: `mojolearn.manifold.DiffusionMap` only (not in `mojolearn.__all__`), so no namespace walked it; the other classes
#: of `manifold.__all__` are top-level ones, walked once under their first name. Lane coverage-audit-1 (2026-11-30)
#: added DiffusionMap to `mojolearn.__all__` (it was top-level in `_LAZY_NAMES` and documented): it is now walked at
#: the top level and `manifold` adds nothing; it stays for a future manifold-only class
_generic_NAMESPACES = ("", "model_selection", "models", "training", "tokenizer", "manifold")
#: rows and features of the generic fixture
_generic_ROWS = 64
_generic_FEATURES = 4
#: read by generic-digest, left out of generic-attrs
_generic_DIGESTS = ("digest_", "training_digest_")
#: the classes whose digest_ moves as the model is used (their random draws continue from one call to the next),
#: as `_mode.CheckMixin.digest_` documents; generic-digest does not hold them to an unmoved digest across a call
_generic_DIGEST_MOVES_WHEN_USED = ("IterativeImputer", "LatentDirichletAllocation", "MinCovDet")
#: attribute and dictionary-key words that name a record which is not arithmetic (timing, the box, the files)
_generic_NOT_ARITHMETIC = (r"time|elapsed|duration|seconds|vendor|thread|backend|platform|hostname|filename|filepath|directory"
                           r"|device|resident")
#: SIDE WORDS (lane diverge-recipes-1, 2026-12-01). `device` and `resident` joined the words above: the release's
#: comparison holds every column's lane value equal to the CPU column's (tools/identity_admission_guard.py
#: `_cpu_problem`), and these lanes hashed the side itself. The optimizers' `resident_` property ("True once the
#: optimizer state lives on the device", python/mojolearn/_training_impl.py `_Optimizer.resident_`, and
#: _x_sequence_optim.py) read True on a GPU column and False on the CPU column in generic-attrs-sequence
#: (Adafactor ... SGD, 10 classes, sides-diverge-1), and a `device` attribute or key names the side by definition.
#: Neither is arithmetic: the model's answers are hashed through every other name. Bits change (RECORD OWED).
#: Constructor parameters that name the side: `device`, and a nested estimator's `<name>__device` in
#: get_params(deep=True). generic-params and generic-pickle (a class with no row answer hashes its parameters)
#: hashed the value: "cpu" on the CPU column, the GPU's word or None on a GPU column, so all seven generic-params-*
#: and seven generic-pickle-* lanes failed GPU against CPU on both vendors (sides-diverge-1; generic.py:877-880,
#: 991-995 there). The name is still hashed (the parameter exists on both sides), its value is not.
_generic_SIDE_PARAMS = ("device",)
#: Fitted attributes a GPU fit keeps on the device and materializes on its first read through the native attribute
#: slot (bindings/neighbor_query_native_door.mojo `neighbor_query_attribute_c`, its `early` names: IVFIndex
#: `list_data_`, IVFPQIndex `codes_`): on a GPU column they are not in the instance dictionary, so `dir()` did not
#: list them and generic-attrs read one name fewer than on the CPU column, where the fit stores them
#: (generic-attrs-other IVFIndex, generic-attrs-neighbors IVFPQIndex, sides-diverge-1). They are read by name.
#: Public records of WHICH ROUTE ran, not of the model: `n_boruvka_rounds_` (AgglomerativeClustering, HDBSCAN) is the
#: GPU linkage's Boruvka round count and -1 on the host route (hierarchy/linkage_fit_host_impl.mojo; the host takes
#: Prim's walk to the same tree), so generic-attrs-other differed GPU against CPU on both vendors (sides-diverge-1).
#: python/mojolearn/_digest_fields.py lists it in NOT_STATE (neither digest hashes it) for the same reason.
_generic_ROUTE_RECORDS = ("n_boruvka_rounds_",)
_generic_DEVICE_HELD_ATTRIBUTES = {"IVFIndex": ("list_data_",), "IVFFlat": ("list_data_",),
                                   "IVFPQIndex": ("codes_",)}
#: fitted records whose name does not say they hold a time but whose value carries one: name -> how many leading
#: members are arithmetic. `fit_loop_` is `(executed iterations, loop wall time in ms)` on every family that stores
#: it (KMeans, MiniBatchKMeans, the forests and boosters, the decompositions, label propagation, the linear, recurrent
#: and convolutional fits; python/mojolearn/_digest_fields.py leaves it out of digest_ for the same reason). Its count
#: is digested, its milliseconds never: they differ on every run, so generic-attrs read the clean and the restored run
#: of one source as different (w3-fix-10-s4, sab2b-mul_add-generic-cpu "restoration changed the clean result").
_generic_TIMED_RECORDS = {"fit_loop_": 1}
#: SIDE RECORDS (lane arms-all-api-4, 2026-12-01): public attributes whose VALUE names the side, so it differs between
#: the GPU and the CPU column by design and is never hashed (diverge-recipes-1 added `resident` to the side words
#: above), but which are still public endpoints that must RUN: generic-attrs reads each one the class has, asserts
#: its type and the value the CPU column must hold, and hashes its name and type only (the same bytes on every
#: column). {name: (type, value required on the CPU column, why)}. tools/endpoint_arm_reach.py reads THIS table
#: (ast, `_generic_SIDE_RECORDS`): an endpoint `<class>.<name>:get` run by a generic-attrs lane counts as run by
#: that lane (`side_record_run`), not as one a fault arm must move, since no fault can move a value the lane does
#: not hash. Before this, `resident_` was skipped by name and its ten optimizer endpoints ran in no lane.
_generic_SIDE_RECORDS = {
    "resident_": ("bool", False, "True once the optimizer state lives on the device "
                                 "(python/mojolearn/_training_impl.py `_Optimizer.resident_`, _x_sequence_optim.py)"),
}
_generic_MISSING = object()
#: THE TREES GROUP'S ENSEMBLE BOUND (lane slow-lanes-1, 2026-11-26). The four fitting trees lanes (generic-attrs-,
#: generic-pickle-, generic-digest-trees here and check-generic-trees in checks_generic.py) fitted every class at its
#: own default size: GradientBoosting's n_estimators=None is 1000 SymmetricTree iterations, the forests 100 trees.
#: On the L40S (nvc-ab-20261127T015224Z-34c011, wheels 01a74234110b) that made them the four slowest lanes of both
#: steps: verify units of 56-160 s (generic-pickle-trees/odd 160 s; every other lane's unit at most 23 s) and record
#: lanes of 474-666 s, which set the record's 771 s wall. These lanes hold the shared MECHANISMS (attributes, copies,
#: digests, check), and an ensemble of 8 members runs the same tree build, leaf, vote and sum kernels as one of 1000;
#: so, before the fit, a class's n_estimators (the canonical member count: every boosting alias resolves to it, see
#: _boosting_param_names.py) that is unset or above the bound is set to the bound. The class list, the parts, the
#: fixtures and the fixture's rows are unchanged; params lanes (no fit) are unchanged. What 8 no longer reaches here:
#: GradientBoosting's auto-resolved Ordered boosting (taken at 500 or more iterations, ensemble.py
#: _ORDERED_MIN_ITERATIONS) and its default leaf-estimation iterations above 200 iterations
#: (bindings/gbdt_config_run.mojo gbdt_fit_words); both stay covered by their own lanes (gbdt-ordered-weights,
#: gbdt-cat-bootstrap, the OrderedRMSE lanes and the gbdt-* families at their recorded sizes). A class whose fit
#: refuses the bound is fitted again at its own size, so the bound never turns a fitted class into an n/a part.
#: A correctness-check size (AGENTS.md part 4, bounded fixtures), never a product dispatch rule.
#:
#: 3 MEMBERS AND 8 ITERATIONS (lane verify-speed-2, 2026-11-28). The 0.9.0 Apple record
#: (tools/identity_record_seconds/apple.json, mean seconds a cell) still had these mechanism lanes among its slowest at
#: 8 members: check-generic-trees 59.6 s a cell, generic-pickle-linear 50.7, check-generic-linear 49.5,
#: generic-digest-decomp 40.3, check-generic-neighbors 27.4, generic-pickle-neighbors 24.2, generic-attrs-trees 19.9,
#: check-generic-decomp 17.4, generic-attrs-neighbors 16.7, against 0.2-0.8 s on the CPU column for the same 64 x 4
#: fixture: the Apple cost is paid per member, per iteration and per launch, not per row. So (1) the trees bound is 3
#: members: the smallest ensemble whose vote, sum and average fold a first, a middle and a last member (2 would only
#: pair two), through the same member build, predict, vote and sum kernels as 8; (2) the linear, decomp and
#: neighbors groups bound their ITERATION counts the same way: an int `max_iter` or `n_iter` above 8 is set to 8 and an
#: int `n_init` above 2 to 2 (unset and non-positive values are the class's own "no limit" or "auto" and are left
#: alone). These lanes read the fitted MECHANISMS (attributes, copies, digests, check), and 8 iterations (2 restarts)
#: run the same iteration body, stopping test and best-of-restarts selection as 1000 (4): the iteration body is what
#: crosses the devices and what a copy or a digest must carry. What these lanes no longer reach is each class's
#: converged answer and any phase that starts after iteration 8. THE PHASES THE PRODUCT KEYS ON AN ITERATION COUNT
#: in these groups, and the family lane that holds each (lane verify-strength-1, 2026-11-28, read from the kernels):
#:   TSNE's post-exaggeration steps, momentum and rate from iteration 250 (x_ann/tsne_device.mojo:910-912):
#:     x-ann-tsne and x-ann-tsne-pca (300 and 252 steps).
#:   SGD's n_iter_no_change stop and the adaptive rate's divide (x_linear/sgd.mojo:389-399, :1327,
#:     sgd_end.mojo:109, :199): x-sgd-clf-w part `stop` and x-sgd-reg-sw part `adaptive`, added by that lane: before
#:     it every x-sgd lane fitted at tol=None, which switches the test off, so these mechanism lanes were the only
#:     fits that could stop, and no lane divided a rate.
#:   The L-BFGS history filling and wrapping at 10 pairs (x_linear/lbfgs.mojo:38, :147-151): the Huber and logistic
#:     lanes at max_iter 30 to 100 (x-huber, x-huber-sw, x-logistic-cv), IF their fits take more than 10
#:     steps; not shown from a run (RUN OWED: read n_iter_).
#:   NMF's multiplicative-update convergence test every 10 iterations (x_decomp/nmf_dev.mojo:46, :248): x-decomp-nmf
#:     (solver mu, max_iter 40 and 20; the test is that solver's only stop).
#:   The quantile solver's reads every 10 and 16 iterations (x_linear/quantile.mojo:263, quantile_grid.mojo:40, :677)
#:     and ARD's and BayesianRidge's batched reads every 8 (x_linear/ard_grid.mojo:42, :352, device.mojo:6170):
#:     x-quantile (max_iter 300), x-ard (max_iter 50), x-bayes-ridge (default), IF they run that long (RUN OWED).
#:   Trees: GradientBoosting's Ordered boosting from 500 iterations and its default leaf-estimation iterations above
#:     200 (the paragraph above).
#:   LatentDirichletAllocation's evaluate_every test (x_decomp/lda_fit.mojo:123) is reached by no lane, bounded or
#:     not (no lane sets evaluate_every): reported by lane verify-strength-1, not changed here. A fit that refuses a bound is fitted again at the class's own size, exactly
#: as before. The class list, the parts, the nine fixtures and the 64 x 4 rows are unchanged; params lanes (no fit)
#: are unchanged. Bits change on every column together (LANE_REVISIONS `verify-light-20261128-2`: the `*-bound-20261128-1` names this comment first cited were never written, RECORD OWED).
_generic_ENSEMBLE_BOUND = 3
_generic_ITER_BOUND = 8
_generic_RESTART_BOUND = 2
#: group -> ((parameter, bound, an unset value is the class's default size and is bounded too), ...)
_generic_ITERATION_PARAMS = (("max_iter", _generic_ITER_BOUND, False), ("n_iter", _generic_ITER_BOUND, False),
                             ("n_init", _generic_RESTART_BOUND, False))
_generic_BOUNDS = {
    "trees": (("n_estimators", _generic_ENSEMBLE_BOUND, True),),
    "linear": _generic_ITERATION_PARAMS,
    # the kernel classes were in the linear group until the family split (lane untangle-lanes): the same bounds
    "kernel": _generic_ITERATION_PARAMS,
    "decomp": _generic_ITERATION_PARAMS,
    "neighbors": _generic_ITERATION_PARAMS,
}


def _generic_bound_ensemble(est, group):
    """Set `est`'s size parameters of `_generic_BOUNDS[group]` that are above their bound (or, where the entry says
    so, unset) to the bound; returns {name: its own value} of those it set, to restore on a refusal."""
    bounds = _generic_BOUNDS.get(group, ())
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


def _generic_fixture(X, yc, yr):
    """The bounded generic fixture: non-negative rows (count, chi2 and NMF style classes accept them), the class
    labels, a strictly positive regression target (Poisson, Gamma and Tweedie accept it), the same target as a series
    for the classes whose fit takes `y` first, and four fold groups for the group splitters."""
    rows, cols = _generic_ROWS, _generic_FEATURES
    Xp = np.ascontiguousarray(np.abs(np.asarray(X[:rows, :cols], dtype=np.float32)))
    ycp = np.ascontiguousarray(np.asarray(yc[:rows]))
    yrp = np.ascontiguousarray(np.abs(np.asarray(yr[:rows], dtype=np.float32)) + np.float32(1.0))
    series = yrp.copy()
    groups = np.ascontiguousarray(np.arange(rows, dtype=np.int64) % 4)
    return Xp, ycp, yrp, series, groups


#: THE CLASS RECIPES (lane arms-all-api-2, 2026-11-30). A class the bare generic fixture cannot fit (its constructor
#: requires an argument the declared type does not give, or its fit refuses the 64 x 4 rows: it wants a square
#: matrix, a series, 3-D rows, a second target column, fewer components than its default) was recorded
#: "n/a:generic-fixture" and NO generic lane ran it, while tools/verification_endpoints.py credited these lanes with
#: its digest_, attribute, pickle and check endpoints. A recipe is the smallest parameter set and input that fits the
#: class on the SAME bounded fixture, built from the fixture's own rows, labels and target (no per-class data); its
#: first fit argument, when it is an array, is then the class's rows for every answer the lane reads. A recipe that
#: still refuses leaves the class n/a exactly as before (the refusal is its part), never a failure.
#: BayesianGaussianMixture is here for another reason: at its default n_components=1 every label is 0, so no fault
#: in its device label pass could move its check (coverage_sabotage.tsv post090-bgmm-argmax-gpu); two components.
#: checks_generic.py `_checks_generic_recipe` is the same table (each fragment spells what it reads): keep them equal.
#: tools/identity_lanes/generic_fixture_na.tsv lists the (lane, class) pairs that still run nothing; the reach tool
#: (tools/endpoint_arm_reach.py) credits a generic lane with a class only when it is not listed there.
#: Bits change on every column together for the classes that start running (RECORD OWED).
def _generic_recipe(name, Xp, ycp, yrp):
    """{"params": constructor keywords, "fit": fit arguments} for the class named `name`, or {} (the declared-type
    default of `_generic_build` / `_generic_fit_args`)."""
    rows = Xp.shape[0]

    def affinity():
        # a dense, symmetric, strictly positive similarity of the fixture's rows (the square matrix the graph and
        # diffusion classes take): exp(-squared distance), float32, elementwise in a fixed order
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
        # lane arms-e (2026-12-02): the structured (event, time) target RandomSurvivalForest.fit takes (the layout of
        # sksurv.util.Surv.from_arrays: bool, float64): the strictly positive target as the time, every fourth row
        # censored by position, so events and censoring both occur whatever the fixture holds
        y = np.zeros(rows, dtype=[("event", "?"), ("time", "<f8")])
        y["event"] = (np.arange(rows) % 4) != 3
        y["time"] = yrp.astype(np.float64)
        return y

    def lags():
        # lane arms-e: eight strictly increasing positive lag distances from the fixture's first column (sorted,
        # plus 1 .. 8), the empirical variogram's x axis VariogramModel.fit takes
        return np.ascontiguousarray((np.sort(Xp[:8, 0]) + np.arange(1, 9, dtype=np.float32)).astype(np.float32))

    def semivariance():
        # lane arms-e: the target's first eight values sorted, a non-decreasing positive semivariance for `lags`
        return np.ascontiguousarray(np.sort(yrp[:8]).astype(np.float32))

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
        "RegressOut": lambda: {"fit": (Xp, np.ascontiguousarray(yrp[:, None]))},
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
        # THE SURVX AND GEOSTAT RECIPES (lane arms-e, 2026-12-02). The bare fixture fitted none of these, so the
        # generic lanes of the survx and geostat groups ran no arithmetic of their own and no fault arm could move
        # them: RandomSurvivalForest refuses a plain label vector ("y must be a structured array"), the AFT fitters
        # take the class labels as durations (zeros), and VariogramModel.fit takes (lags, semivariance), not rows.
        # Their arms (tools/identity_lanes/coverage_sabotage.tsv: coverage-survx-rsf-gain-cpu/-gpu,
        # coverage-survx-aft-newton-candidate, coverage-geostat-model-spherical) name these lanes. checks_generic.py
        # spells the survx ones too (VariogramModel has no `check`). Bits change on those lanes (RECORD OWED; none had
        # a reference).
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
        "VariogramModel": lambda: {"fit": (lags(), semivariance()), "answer": ("variogram", lags())},
    }
    for recurrent in ("RNN", "LSTM", "GRU"):  # small-loop(the three recurrent cells): rows as 2 steps of 2 features
        table[recurrent + "Classifier"] = lambda: {"fit": (np.ascontiguousarray(Xp.reshape(rows, 2, 2)), ycp)}
        table[recurrent + "Regressor"] = lambda: {"fit": (np.ascontiguousarray(Xp.reshape(rows, 2, 2)), yrp)}
    table.update(_generic_more_recipes(Xp, ycp, yrp))
    # AutoARIMA (lane arms-all-api-3): its fit refuses before a search ("call search() before fit()"), so the
    # arms-all-api-2 recipe's bare fit left it n/a in generic-attrs-sequence on the r11 smoke; the smallest search
    # (one non-seasonal order) and then the fit
    table["AutoARIMA"] = lambda: {"params": {"endog": yrp.copy()},
                                  "use": [("search", (), {"d": range(1), "D": range(1), "p": range(1, 2),
                                                          "q": range(1, 2), "P": range(1), "Q": range(1)}),
                                          ("fit", (), {})]}
    make = table.get(name)
    return make() if make is not None else {}


#: THE RECIPES OF THE CLASSES NO GENERIC FIT REACHES (lane arms-all-api-3, 2026-11-30). On the r11 verify smoke
#: (a5b9289abee0, L40S) tools/endpoint_arm_reach.py --check listed 238 public endpoints `no_lane_generic_not_run`:
#: their census lanes are these generic lanes, and the class was "n/a:generic-fixture" in every one of them, so no
#: lane ran the endpoint and no fault arm could move it. 66 of them ran already (the arms-all-api-2 recipes;
#: generic_fixture_na.tsv is now regenerated from that smoke); the rest are classes whose constructor takes the data
#: it works on (optimizers, schedules, neural blocks and states, trainers, explainers, the host and imported tree
#: models, tokenizers, containers, the splitters with a required size) or whose fit takes more than the rows. A
#: recipe here may also give:
#:   "make":  f(ml, ctor) -> the object, where the class is built by a classmethod, a chain or around a fitted model
#:            (`ctor` is the class through the device-bound view, so a loader that takes device= carries the side);
#:   "use":   [(method, args, kwargs), ...] run in order IN PLACE OF fit (an optimizer's step, a search then a fit,
#:            a trainer's step; [] for an object that is ready once built), bounded exactly as a fit is;
#:   "answer": (method, input) the answering call the pickle and digest parts read (input None: called without one);
#:   "no_clone": why a copy rebuilt from get_params cannot answer as the original (it would share the arrays the
#:            original updates in place), recorded as the clone's part instead of compared.
#: Every input is cut from the same bounded fixture (64 x 4 rows, its labels and target) or from the harness's own
#: weight builders (`_block_weights`, `_nn_endpoints_mamba_weights`, `_byte_lm_params`,
#: `_trees_import_xgb`, `_synthetic_bpe`, read when the lane runs). A recipe the product refuses leaves the class n/a
#: exactly as before (the refusal is its part), never a failure; a refusal naming the device still fails the cell.
#: NOT HERE, by design: ParallelByteLanguageModelTrainer (a `devices=` multi-GPU driver with no CPU side, carried by
#: the psd-byte-lm lanes); the `check` of the optimizers (Adam, AdamW, SGD: their step returns nothing to compare)
#: and of Harmony (check passes the rows only; its answer needs `batch`). Cost on the L40S: one optimizer step,
#: schedule table, block forward, 3-tree fit or one trainer step per class per side, all at 64 rows or smaller.
def _generic_more_recipes(Xp, ycp, yrp):
    """{class name: recipe maker} of `_generic_recipe`'s second table (see the comment above)."""
    import os
    import tempfile
    rows = Xp.shape[0]

    def fresh(a):
        return np.ascontiguousarray(np.array(a, dtype=np.float32, copy=True))

    def optimizer():
        # one step of the fixture's rows as the parameter and its reversed rows as the gradient
        return {"params": {"params": [fresh(Xp)]}, "use": [("step", ([fresh(Xp[::-1])],), {})],
                "no_clone": "its constructor takes the arrays its step updates in place, so a copy rebuilt from "
                            "get_params would share and step them again"}

    def schedule(**params):
        return {"params": params, "use": [], "answer": ("lr_values", 8)}

    def saved_host(ml, ctor, build):
        with tempfile.TemporaryDirectory(prefix="ib-generic-host-") as tmp:
            path = os.path.join(tmp, "model.npz")
            build(ml).fit(Xp, yrp).save(path)
            return ctor.from_file(path)

    def transformer_weights():
        shapes = {"input_layernorm.weight": (8,), "post_attention_layernorm.weight": (8,),
                  "q_proj.weight": (8, 8), "k_proj.weight": (4, 8), "v_proj.weight": (4, 8), "o_proj.weight": (8, 8),
                  "gate_proj.weight": (16, 8), "up_proj.weight": (16, 8), "down_proj.weight": (8, 16)}
        return _block_weights("generic-transformer", shapes,
                              near_one=("input_layernorm.weight", "post_attention_layernorm.weight"))

    def transformer_state(ml, ctor):
        # the caches at the shapes the block allocates for itself (2 sequences, 4 tokens)
        st = ml.TransformerBlock(transformer_weights(), n_heads=2, n_kv_heads=1).allocate_state(2, max_tokens=4)
        return ctor(2, 1, 4, 4, np.zeros(np.asarray(st.k_cache).shape, dtype=np.float32),
                    np.zeros(np.asarray(st.v_cache).shape, dtype=np.float32))

    def tree_model(ml):
        return ml.RandomForestRegressor(n_estimators=3, max_depth=3, random_state=0).fit(Xp, yrp)

    # every input below is built only when its class's recipe is asked for (the harness helpers it reads belong to
    # other fragments and are resolved when the lane runs)
    def ids():
        return np.ascontiguousarray((np.arange(rows, dtype=np.int64) * 3 % 8).reshape(8, 8))

    def slab():
        return _seq(Xp, 2, 4, 32)

    def imported():
        return _trees_import_cols(np.concatenate([Xp, Xp[:, :2]], axis=1))

    def codes():
        # two columns of dense category codes 0..k-1 (the `sources` of the two-level model), the rest the rows
        out = fresh(Xp)
        out[:, 0] = np.arange(rows) % 3
        out[:, 1] = (np.arange(rows) // 3) % 4
        return out

    def wide():
        # the 8 inputs of the fixed 8-16-3 MLP: the rows and the rows reversed by column
        return np.ascontiguousarray(np.concatenate([Xp, Xp[:, ::-1]], axis=1), dtype=np.float32)

    def lm_ids(skip, windows):
        lm = LM_CONFIG_SHAPES[0]
        return np.stack([_ids(Xp[skip + 16 * k:], lm["batch"], lm["length"] + 1, vocab=lm["vocab_size"])
                         for k in range(windows)])  # small-loop(one or two token windows)

    def language_model(ml, ctor):
        cfg = ml.LanguageModelConfig(**LM_CONFIG_SHAPES[0])
        return ctor(_byte_lm_params(cfg)[1], shape=cfg, data_schedule={"lane": "generic"})

    def imported_model(ml, ctor):
        # The model's thresholds are drawn from the first 100 FINITE values of each column
        # (`_trees_import_xgb` indexes `col[isfinite][0..99]`): the 64 fixture rows with a NaN in every seventh cell
        # hold 55 per column, so the r13 smoke read IndexError ("index 79 is out of bounds for axis 0 with size 55")
        # and ImportedTreeModel was n/a in every generic trees lane. The thresholds come from the rows three times
        # (192 rows, at least 164 finite per column); the answer is still the 64 rows (lane arms-all-api-4).
        return ctor(model_str=_trees_import_xgb(_trees_import_cols(np.concatenate(
            [np.concatenate([Xp, Xp[:, :2]], axis=1)] * 3)), "reg:squarederror", 0, 13))

    table = {name: optimizer for name in ("Adam", "AdamW", "SGD", "Adafactor", "Adagrad", "Adamax", "LAMB", "Lion",
                                          "NAdam", "RMSprop")}  # small-loop(the ten optimizer names)
    table.update({
        "StepLR": lambda: schedule(base_lr=0.1, step_size=2),
        "ExponentialLR": lambda: schedule(base_lr=0.1, gamma=0.5),
        "OneCycleLR": lambda: schedule(max_lr=0.1, total_steps=8),
        "ConstantLR": lambda: schedule(peak_lr=1e-3, warmup_steps=2),
        "WarmupCosineLR": lambda: schedule(peak_lr=1e-3, warmup_steps=2, total_steps=8),
        "WarmupLinearLR": lambda: schedule(peak_lr=1e-3, warmup_steps=2, total_steps=8),
        "Embedding": lambda: {"params": {"num_embeddings": 8, "embedding_dim": 4, "weight": fresh(Xp[:8])},
                              "use": [], "answer": ("forward", ids())},
        "Conv1d": lambda: {"params": {"in_channels": 2, "out_channels": 2, "kernel_size": 2},
                           "fit": (fresh(Xp).reshape(8, 2, 16),)},
        "TransformerBlock": lambda: {"params": {"weights": transformer_weights(), "n_heads": 2, "n_kv_heads": 1},
                                     "use": [], "answer": ("forward", _seq(Xp, 2, 4, 8))},
        "TransformerState": lambda: {"make": transformer_state, "use": [], "answer": ("keys", None)},
        "Mamba1Block": lambda: {"params": {"weights": _nn_endpoints_mamba_weights("mamba1", "generic-mamba1")},
                                "use": [], "answer": ("forward", slab())},
        "Mamba2Block": lambda: {"params": {"weights": _nn_endpoints_mamba_weights("mamba2", "generic-mamba2")},
                                "use": [], "answer": ("forward", slab())},
        "Mamba3Block": lambda: {"params": {"weights": _nn_endpoints_mamba_weights("mamba3", "generic-mamba3")},
                                "use": [], "answer": ("forward", slab())},
        "CNNClassifier": lambda: {"params": {"input_shape": (1, 4, 4), "conv_channels": (2,), "max_iter": 2},
                                  "fit": (fresh(Xp).reshape(16, 1, 4, 4), np.ascontiguousarray(ycp[::4]))},
        "Sequential": lambda: {"make": lambda ml, ctor: ctor().linear(2).relu().linear(1).compile(
                                   loss="mse", optimizer="adam", lr=0.01),
                               "use": [("fit", (Xp, yrp), {"epochs": 1, "batch_size": 16, "seed": 0})],
                               "answer": ("predict", Xp)},
        "ProphetForecaster": lambda: {"params": {"n_changepoints": 4},
                                      "fit": (np.arange(rows, dtype=np.float64), yrp)},
        "Array": lambda: {"make": lambda ml, ctor: ctor.from_list(Xp[:4].tolist(), "<f4"), "use": [],
                          "answer": ("tobytes", None)},
        "BpeTokenizer": lambda: {"make": lambda ml, ctor: _synthetic_bpe(ml), "use": [],
                                 "answer": ("encode", "the generic lane encodes these bytes 0123")},
        "TrainedBpeVocabulary": lambda: {"make": lambda ml, ctor: ml.tokenizer.BpeVocabularyTrainer(
                                             vocab_size=260, min_frequency=1).train(
                                             ["the cat sat on the mat", "the dog sat on the log"]),
                                         "use": []},
        "LanguageModelTrainer": lambda: {"make": language_model, "use": [("train_steps", (lm_ids(0, 2),), {})],
                                         "answer": ("evaluate", lm_ids(32, 1)[0])},
        "HostForest": lambda: {"make": lambda ml, ctor: saved_host(ml, ctor, lambda m: m.RandomForestRegressor(
                                   n_estimators=3, max_depth=3, random_state=0)),
                               "use": [], "answer": ("predict", Xp)},
        "HostGBDT": lambda: {"make": lambda ml, ctor: saved_host(ml, ctor, lambda m: m.GradientBoosting(
                                 n_estimators=3, random_state=0)),
                             "use": [], "answer": ("predict", Xp)},
        "ImportedTreeModel": lambda: {"make": imported_model, "use": [], "answer": ("predict", imported())},
        "ExperimentalTwoLevelFeatureFreq": lambda: {"params": {"sources": [0, 1]}, "fit": (codes(), yrp)},
        "OrderedRMSE": lambda: {"use": [("fit", (Xp, yrp), {"permutation": np.arange(rows, dtype=np.int64)[::-1]
                                                           .copy()})],
                                "answer": ("predict", Xp)},
        "TreeExplainer": lambda: {"make": lambda ml, ctor: ctor(tree_model(ml), Xp[:16]), "use": [],
                                  "answer": ("shap_values", Xp[:8])},
        "KernelExplainer": lambda: {"make": lambda ml, ctor: ctor(tree_model(ml), Xp[:16], random_state=0),
                                    "use": [], "answer": ("shap_values", Xp[:4])},
        "PermutationExplainer": lambda: {"make": lambda ml, ctor: ctor(ml.Ridge(alpha=1.0).fit(Xp, yrp), Xp[:16],
                                                                       random_state=0),
                                         "use": [], "answer": ("shap_values", Xp[:4])},
        "LeavePOut": lambda: {"params": {"p": 2}},
        "LeavePGroupsOut": lambda: {"params": {"n_groups": 2}},
        "PredefinedSplit": lambda: {"params": {"test_fold": np.arange(rows, dtype=np.int64) % 4 - 1}},
    })
    # THE STANDALONE LAYERS (lane covn-digest, 2026-12-01). LayerNorm, MoEBlock and the CNN layers gained `digest_`
    # (python/mojolearn/_digest_rows_neural.py); every one but Dropout2d and the adaptive pools requires a size, so
    # without a recipe the generic lanes read "n/a: its constructor requires ..." and no lane read the new digests.
    # Each is built at the smallest size from the fixture's own rows (a (16, 1, 4, 4) image stack, a (8, 2, 16) signal
    # stack, the 64 x 4 rows themselves) and answers with `forward`; the layers whose forward updates their state in
    # training mode (the batch norms, Dropout2d, BasicBlock) run one training forward and then `eval`, so the answer
    # the digest must not move across is read-only. LanguageModelInference is the CPU inference of the trainer's
    # parameters (`_byte_lm_params`, the trainer recipe's), answered with `loss_bits` on one token window.
    # Bits change on every column together (RECORD OWED): generic-params-, generic-attrs-, generic-pickle-,
    # generic-digest-sequence and -other.
    def images():
        return np.ascontiguousarray(fresh(Xp).reshape(16, 1, 4, 4))

    def signals():
        return np.ascontiguousarray(fresh(Xp).reshape(8, 2, 16))

    def layer(params, x, train_first=False):
        use = [("forward", (x,), {}), ("eval", (), {})] if train_first else []
        return lambda: {"params": params, "use": use, "answer": ("forward", x)}

    def inference(ml, ctor):
        cfg = ml.LanguageModelConfig(**LM_CONFIG_SHAPES[0])
        return ctor(_byte_lm_params(cfg)[1], shape=cfg)

    table.update({
        "LayerNorm": lambda: layer({"normalized_shape": Xp.shape[1]}, fresh(Xp))(),
        "MoEBlock": lambda: layer({"hidden_size": Xp.shape[1], "intermediate_size": 8, "num_experts": 4, "top_k": 2,
                                   "random_state": 0}, fresh(Xp))(),
        "Conv2d": lambda: layer({"in_channels": 1, "out_channels": 2, "kernel_size": 2, "random_state": 0},
                                images())(),
        "MaxPool2d": lambda: layer({"kernel_size": 2}, images())(),
        "AvgPool2d": lambda: layer({"kernel_size": 2}, images())(),
        "MaxPool1d": lambda: layer({"kernel_size": 2}, signals())(),
        "AvgPool1d": lambda: layer({"kernel_size": 2}, signals())(),
        "AdaptiveAvgPool2d": lambda: layer({"output_size": 3}, images())(),
        "AdaptiveMaxPool2d": lambda: layer({"output_size": 3}, images())(),
        "BatchNorm2d": lambda: layer({"num_features": 1}, images(), train_first=True)(),
        "BatchNorm1d": lambda: layer({"num_features": Xp.shape[1]}, fresh(Xp), train_first=True)(),
        "Dropout2d": lambda: layer({"p": 0.5, "random_state": 0}, images(), train_first=True)(),
        "BasicBlock": lambda: layer({"inplanes": 1, "planes": 2, "random_state": 0}, images(), train_first=True)(),
        "LanguageModelInference": lambda: {"make": inference, "use": [], "answer": ("loss_bits", lm_ids(32, 1)[0])},
    })
    # `_generic_run` looks a recipe up by the class's own `__name__`, and `mojolearn.LanguageModelTrainer` is
    # `SmallByteLanguageModelTrainer` (python/mojolearn/language_model.py: `LanguageModelTrainer =
    # SmallByteLanguageModelTrainer`), so the recipe above never applied: generic-attrs-other and generic-pickle-other
    # read "its constructor requires parameters=" on the r13 smoke and its step_ and data_schedule ran in no lane
    # (lane arms-all-api-4).
    table["SmallByteLanguageModelTrainer"] = table["LanguageModelTrainer"]
    return table


#: THE CLASSES WITH NO GPU IMPLEMENTATION (lane smoke3-lanes-tests, 2026-11-30): {class name: reason}. Their product
#: refuses an explicit device='gpu' by name (core/function_device.mojo `function_device_gpu_unimplemented`: "it has no
#: GPU implementation"), which is right by design (the selector refuses, never widens), and their own lane is declared
#: `_one_sided(missing="gpu")`, which carries their CPU side. In a generic lane the class is one part of a lane that
#: has both sides, so the lane-level `_one_sided` cannot apply; the class's part reads the one-sided words on BOTH
#: sides (the same bytes in every column, never a GPU n/a against a CPU digest), and it is never fitted here. Verify smoke of 4ee0bc99c7 (L40S and the Apple laptop): the recipe of
#: arms-all-api-2 made KaplanMeierFitter fit, and its GPU side failed generic-attrs-other and generic-pickle-other on
#: the refusal. The fitting mechanisms (attrs, pickle, digest) do not build such a class at all; the unfitted params
#: lane still walks it on both sides (its constructor does not refuse the side).
#: Found by grepping every `function_device_admit` / `function_device_decide` whose has_gpu is False and
#: every `_one_sided(missing="gpu")` lane: the only public CLASS that takes device= with no GPU implementation is
#: KaplanMeierFitter (bindings/survival_unpack.mojo `_SURV_HAS_GPU = False`, `_device`); the other host-only names are
#: functions (no generic lane walks them) or take no device at all (NON_COMPUTING in python/mojolearn/_verify_device.py:
#: the view passes them through unchanged, the same on both sides). KaplanMeierFitter has no `check`, so no
#: check-generic lane walks it. A class added here has its own one-sided lane.
#: lane gpu-owed (2026-12-02): KaplanMeierFitter left this table (it runs on the GPU set: survival/km_device.mojo), so
#: the generic lanes fit it on both sides; the table is empty until a class with no GPU implementation appears.
_generic_NO_GPU_SIDE = {}


def _generic_no_gpu_part(cls):
    """The one-sided part of a class with no GPU implementation, the same on both sides, else None."""
    reason = _generic_NO_GPU_SIDE.get(cls.__name__)
    return None if reason is None else f"n/a:one-sided: no GPU implementation: {reason}"


def _generic_class_fixture(fixture, recipe):
    """The fixture a class's parts read: its recipe's first fit argument as the rows when that is an array."""
    fit = recipe.get("fit")
    if fit and isinstance(fit[0], np.ndarray):
        return (fit[0],) + tuple(fixture[1:])
    return fixture


def _generic_words(exc):
    import re
    return re.sub(r"0x[0-9a-fA-F]+", "0x?", " ".join(str(exc).split()))[:160]


def _generic_tag(words):
    """`words` as uint8 bytes, the one spelling `_h` takes for text."""
    return np.frombuffer(str(words).encode("utf-8"), dtype=np.uint8)


def _generic_not_arithmetic(name):
    import re
    return re.search(_generic_NOT_ARITHMETIC, str(name).lower()) is not None


def _generic_param_value(key, value, out):
    """Append parameter `key` and its value to `out`; a parameter that names the side (`_generic_SIDE_PARAMS`, also
    as a nested `<name>__device`) by its name only."""
    out.append(_generic_tag(key))
    if str(key).rpartition("__")[2] in _generic_SIDE_PARAMS:
        out.append(_generic_tag("<side>"))
        return
    _generic_arrays(value, out)


def _generic_arrays(value, out, depth=0):
    """Append to `out` the numeric arrays that spell `value`: numbers by their bytes (int64, float64 or the numpy
    scalar's own dtype), numeric arrays as they are, text as utf-8 bytes, containers element by element (dictionary
    keys sorted), a nested estimator by its class name and its digest_, anything else by its class name only (never an
    address)."""
    if depth > 3:
        out.append(_generic_tag("<deeper>"))
        return
    if value is None:
        out.append(_generic_tag("<None>"))
    elif isinstance(value, (bool, np.bool_)):
        out.append(np.asarray([bool(value)], dtype=np.bool_))
    elif isinstance(value, np.generic) and value.dtype.kind in "iufcb":
        out.append(np.asarray(value).reshape(1))
    elif isinstance(value, int):
        if -(2 ** 63) <= value < 2 ** 63:
            out.append(np.asarray([value], dtype=np.int64))
        else:
            out.append(_generic_tag(f"<int {value}>"))
    elif isinstance(value, float):
        out.append(np.asarray([value], dtype=np.float64))
    elif isinstance(value, complex):
        out.append(np.asarray([value], dtype=np.complex128))
    elif isinstance(value, str):
        out.append(_generic_tag(f"<str>{value}"))
    elif isinstance(value, (bytes, bytearray)):
        out.append(_generic_tag("<bytes>"))
        out.append(np.frombuffer(bytes(value), dtype=np.uint8))
    elif isinstance(value, np.ndarray):
        out.append(np.asarray(value.shape, dtype=np.int64))
        if value.dtype.kind in "biufc":
            out.append(value)
        elif value.dtype.kind in "US":
            for item in value.ravel():  # driver-loop: over the text entries of one bounded fitted array
                out.append(_generic_tag(item))
        else:
            for item in value.ravel():  # driver-loop: over the objects of one bounded fitted array
                _generic_arrays(item, out, depth + 1)
    elif isinstance(value, dict):
        out.append(_generic_tag(f"<dict {len(value)}>"))
        for key in sorted(value, key=str):  # driver-loop: over the keys of one fitted record
            if _generic_not_arithmetic(key):
                continue
            out.append(_generic_tag(key))
            _generic_arrays(value[key], out, depth + 1)
    elif isinstance(value, (list, tuple)):
        out.append(_generic_tag(f"<{type(value).__name__} {len(value)}>"))
        for item in value:  # driver-loop: over the members of one fitted list
            _generic_arrays(item, out, depth + 1)
    elif isinstance(value, (set, frozenset)):
        out.append(_generic_tag(f"<set {len(value)}>"))
        for item in sorted(value, key=str):  # driver-loop: over the members of one fitted set
            _generic_arrays(item, out, depth + 1)
    elif isinstance(value, type):
        out.append(_generic_tag(f"<class {value.__name__}>"))
    elif callable(getattr(value, "get_params", None)) or hasattr(type(value), "digest_"):
        out.append(_generic_tag(f"<{type(value).__name__}>"))
        out.append(_generic_digest_bytes(value, "digest_"))
    else:
        try:
            arr = np.asarray(value)
        except Exception:  # noqa: BLE001 -- an object with no array view is spelled by its class name
            arr = None
        if arr is not None and arr.dtype.kind in "biufc":
            out.append(np.asarray(arr.shape, dtype=np.int64))
            out.append(arr)
        else:
            out.append(_generic_tag(f"<{type(value).__name__}>"))


def _generic_value_hash(value):
    out = []
    _generic_arrays(value, out)
    return _h(*out)


def _generic_digest_bytes(est, name):
    """The hex digest `name` of `est` as bytes, or a tag naming the exception it raised."""
    try:
        text = getattr(est, name)
    except Exception as exc:  # noqa: BLE001 -- the raise is the record (unfitted, unhashable)
        return _generic_tag(f"<{name} raises {type(exc).__name__}>")
    try:
        return np.frombuffer(bytes.fromhex(str(text)), dtype=np.uint8)
    except ValueError:
        return _generic_tag(f"<{name} not hex>{text}")


def _generic_same(a, b):
    """True when two parameter or attribute values are the same value (the same object, equal numbers or text, equal
    arrays elementwise, NaN equal to NaN)."""
    if a is b:
        return True
    try:
        # A Mojolearn Array (python/mojolearn/_array.py: `__array_interface__`, no `__eq__`) is an array too: compared
        # with `==` it was equal only to itself, so Embedding's `weight` set to its own value read back as "Array where
        # Array was set" (L40S smoke of round 12, generic-params-sequence; lane smoke4-recipes-1, 2026-12-01).
        if any(isinstance(v, np.ndarray) or hasattr(v, "__array_interface__") for v in (a, b)):
            return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=np.asarray(a).dtype.kind in "fc")
        if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
            return True
        same = a == b
        if isinstance(same, np.ndarray):
            return bool(same.all())
        return bool(same)
    except Exception:  # noqa: BLE001 -- values that refuse comparison are the same only by identity
        return False


def _generic_expect_same(before, after, what):
    """Raise naming the first parameter whose value `after` does not hold as `before` did."""
    if sorted(before) != sorted(after):
        raise AssertionError(f"{what}: get_params keys {sorted(set(before) ^ set(after))} differ")
    for key in sorted(before):  # driver-loop: over one class's parameters
        if not _generic_same(before[key], after[key]):
            raise AssertionError(f"{what}: {key} reads back {type(after[key]).__name__} "
                                 f"where {type(before[key]).__name__} was set")


def _generic_changed(key, value):
    """A changed value of the same numeric type, or None where the type gives no generic change."""
    if key == "device" or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, np.integer)):
        return type(value)(int(value) + 1)
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        return type(value)(value * 2.0 if value != 0 else 1.0)
    return None


def _generic_module_group(module):
    """The group of a module path (`_generic_DOOR_GROUP` by its last component); `other` for a module it does not
    name. Also checks_generic.py's group (one table for both)."""
    return _generic_DOOR_GROUP.get(module.rpartition(".")[2], "other")


def _generic_group(cls):
    return _generic_module_group(cls.__module__)


#: THE WALK LOADS ONLY ITS OWN GROUP (lane post090-vsplit-F, 2026-12-01; docs/plans/VERIFY_FAMILY_SPLIT_2026-12-01.md).
#: The walk read every name of every namespace (`getattr` on each), and a lazy name's first read imports its door
#: and connects that family's bindings (python/mojolearn/_families.py), so every generic lane's process loaded every
#: family and could never be declared to one (bindings/lane_tests/cross_family.json; tools/release_families.py
#: `record_problems`). Now a lane imports only what its group holds, decided WITHOUT importing:
#:   * a top-level lazy name (`mojolearn._LAZY_NAMES`) is in the group of its DOOR module (the module the package
#:     imports for it); a name whose door is None is a submodule, never a class, and is not read;
#:   * a top-level eager name (already loaded by `import mojolearn`) is in the group of its class's defining module,
#:     as before;
#:   * a namespace (`model_selection`, `training`, ...) is in the group of its own module name and is imported only by
#:     that group's lanes; its names that are also top-level names are walked at the top level only, under that name
#:     (the first-name rule the object dedupe applied before).
#: Every class is still walked by exactly one lane, and a class added later lands in its door's group: nothing can
#: fall between the groups. CLASSES THAT MOVED, because the door and the defining module disagree since the doors'
#: classes moved to one module per algorithm (their arms and n/a rows were written for the door groups:
#: generic_class_arms.tsv has BayesianGaussianMixture in the cluster lanes and CalibratedClassifierCV in
#: check-generic-trees): BayesianGaussianMixture linear -> cluster, CalibratedClassifierCV linear -> trees, GCNConv and
#: SAGEConv cluster -> sequence, SCVI other -> sequence, KernelPCA and TSNE decomp -> neighbors, OneClassSVM linear ->
#: neighbors, and the `models` namespace's classes (CausalLM, ParallelCausalLM, CausalLMState, GenerationStream,
#: Checkpoint, SafetensorsFile, HFConfig, ModelPlan, Tokenizer) other -> sequence. Bits change on the lanes of those
#: groups (RECORD OWED); no class is added or dropped. Cost: the walk's reads drop from every public name to the
#: group's; nothing on a product path.
def _generic_walk(namespaces, group):
    """[(namespace, public name, object)] of the public names of `group` (see the comment above), in walk order:
    namespaces in order, names sorted; only those names are read, so only their doors are imported."""
    import importlib
    import mojolearn
    lazy = getattr(mojolearn, "_LAZY_NAMES", {})
    top = set(getattr(mojolearn, "__all__", ()))
    out = []
    for where in namespaces:  # small-loop(the public namespaces, at most six)
        if where and _generic_module_group(where) != group:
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
                own = _generic_module_group(door)
            else:
                own = None
            if own is not None and own != group:
                continue
            try:
                obj = getattr(space, name)
            except Exception:  # noqa: BLE001 -- a name that does not resolve has nothing to walk
                continue
            if own is None and (not isinstance(obj, type) or _generic_group(obj) != group):
                continue
            out.append((where, name, obj))
    return out


def _generic_classes(group, want):
    """(namespace, public name, class) of every public class of `group` (`_generic_walk`) that `want` accepts, in
    name order; a class exported under two names is walked once, under its first name; exception classes are not
    walked (they compute nothing)."""
    seen, found = set(), []
    for where, name, obj in _generic_walk(_generic_NAMESPACES, group):  # small-loop(the group's public names)
        if not isinstance(obj, type) or issubclass(obj, BaseException) or obj in seen:
            continue
        seen.add(obj)
        if want(obj):
            found.append((where, name, obj))
    return found


def _generic_required(fn):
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
def _generic_members(ml, kind, count=2):
    """`count` member estimators of the declared type, built through the view (so on the running side): a
    LogisticRegression or Ridge, then a depth-2 tree."""
    first = ml.LogisticRegression() if kind == "classifier" else ml.Ridge(alpha=1.0)
    if count < 2:
        return [first]
    # read through the view only when the tree is built: the read itself imports the trees door
    tree = ml.DecisionTreeClassifier if kind == "classifier" else ml.DecisionTreeRegressor
    return [first, tree(max_depth=2, random_state=0)]


def _generic_make(ml, where, name, kwargs):
    """`<namespace>.<name>(**kwargs)` through the view."""
    space = getattr(ml, where) if where else ml
    return getattr(space, name)(**kwargs)


def _generic_build(ml, where, name, cls, recipe=None):
    """(object built through the view, None) or (None, why the generic fixture does not apply). A refusal whose words
    name the device raises: it is a failure of the side, never n/a. `recipe` (`_generic_recipe`) gives constructor
    keywords, required ones included; its "make" (lane arms-all-api-3) builds the object instead: f(ml, the class through
    the view)."""
    import re
    kind = getattr(cls, "_estimator_type", None)
    given = dict((recipe or {}).get("params") or {})
    make = (recipe or {}).get("make")
    kwargs = {}
    for param in (_generic_required(cls.__init__) or ()) if make is None else ():
        if param in given:
            continue
        if param in ("estimator", "base_estimator"):
            kwargs[param] = _generic_members(ml, kind, 1)[0]
        elif param == "estimators":
            first, second = _generic_members(ml, kind, 2)
            kwargs[param] = [("a", first), ("b", second)]
        else:
            return None, f"its constructor requires {param}="
    kwargs.update(given)
    try:
        if make is not None:
            est = make(ml, getattr(getattr(ml, where) if where else ml, name))
        else:
            est = _generic_make(ml, where, name, kwargs)
    except Exception as exc:  # noqa: BLE001 -- the class's own refusal of the generic arguments is its record
        words = _generic_words(exc)
        # the side's own word, not `devices=` (a builder's GPU list): DistributedIVFIndex's bare constructor
        # refuses with "use DistributedIVFIndex.from_index(index, devices=...)", the generic fixture not applying
        # (w3-fix-12, gate 9 row 1b); a refusal naming `device` (the view's NoDevice, a side the product refuses)
        # still fails the cell
        if re.search(r"\bdevice\b", words):
            raise
        return None, f"its constructor raised {type(exc).__name__}: {words}"
    try:
        params = est.get_params(deep=False)
    except Exception:  # noqa: BLE001 -- a class without get_params keeps its own seed
        params = {}
    if "random_state" in params and params["random_state"] is None and callable(getattr(est, "set_params", None)):
        est.set_params(random_state=0)
    return est, None


def _generic_fit_args(cls, fixture, recipe=None):
    """(the fit arguments the declared type and the fit signature pick, None) or (None, why there are none); a
    recipe's own fit arguments (`_generic_recipe`, `()` for a fit that takes none) win."""
    Xp, ycp, yrp, series, _groups = fixture
    fit = getattr(cls, "fit", None)
    if not callable(fit):
        return None, "it has no fit"
    if recipe and recipe.get("fit") is not None:
        return tuple(recipe["fit"]), None
    required = _generic_required(fit)
    if required and required[0] == "y":
        if len(required) > 1:
            return None, f"its fit requires {', '.join(required)}"
        return (series,), None
    kind = getattr(cls, "_estimator_type", None)
    if kind == "classifier":
        return (Xp, ycp), None
    if kind == "regressor":
        return (Xp, yrp), None
    if required == []:
        return None, "its fit takes no rows"
    if required is None:
        return (Xp,), None
    if required[0] not in ("X", "A", "x"):
        return None, f"its fit requires {required[0]}= first, not rows"
    if len(required) > 2:
        return None, f"its fit requires {', '.join(required)}"
    return ((Xp, ycp) if len(required) == 2 else (Xp,)), None


def _generic_prepare(ml, fixture, where, name, cls, fit, label, side, failed, group=None, recipe=None):
    """(est, fit args, why). est None and why None: a failure was appended to `failed`. est None with a why: the
    class could not be built. est set with a why: built, not fitted (the why says why). args None with no why: built
    and not asked to fit. In a group of `_generic_BOUNDS` the fit runs at the size bounds; a fit that refuses the
    bound runs again at the class's own size. `recipe`: the class's `_generic_recipe`."""
    try:
        est, why = _generic_build(ml, where, name, cls, recipe)
    except Exception as exc:  # noqa: BLE001 -- a constructor that refuses the side is a failure, never n/a
        failed.append(f"{label}({side!r} side) raised {type(exc).__name__}: {_generic_words(exc)}")
        return None, None, None
    if est is None or not fit:
        return est, None, why
    use = (recipe or {}).get("use")
    if use is not None:
        # a recipe's calls in place of fit (lane arms-all-api-3): `()` stands for the fit arguments, so no part
        # reads them as the class's rows
        args = ()
    else:
        args, why = _generic_fit_args(cls, fixture, recipe)
        if args is None:
            return est, None, why
    own = _generic_bound_ensemble(est, group)
    try:
        try:
            _generic_refit(est, args, recipe)
        except Exception as exc:  # noqa: BLE001 -- the bounded fit refused: the class's own size, never an n/a
            if not own or "device" in _generic_words(exc):
                raise
            est.set_params(**own)
            _generic_refit(est, args, recipe)
    except Exception as exc:  # noqa: BLE001 -- the class's own fit on the generic fixture
        words = _generic_words(exc)
        if "device" in words:
            failed.append(f"{label}.fit refused on the {side} side: {type(exc).__name__}: {words}")
            return None, None, None
        return None, None, f"its fit raised {type(exc).__name__}: {words}"
    return est, args, None


def _generic_refit(est, args, recipe=None):
    """Fit `est` on `args`, or run the recipe's "use" calls in their order in place of fit (lane arms-all-api-3)."""
    use = (recipe or {}).get("use")
    if use is None:
        est.fit(*args)
        return
    for method, call_args, kwargs in use:  # driver-loop: over a recipe's one to three calls
        getattr(est, method)(*call_args, **kwargs)


def _generic_answer(est, args, Xp, recipe=None):
    """(method, input) of the answer the copies and the digest are read through: the recipe's "answer" (lane
    arms-all-api-3), else predict or transform on the rows the object was fitted on; None when there is none."""
    answer = (recipe or {}).get("answer")
    if answer is not None:
        return answer
    method = _generic_answer_method(est, args, Xp)
    return None if method is None else (method, Xp)


def _generic_call(est, answer):
    method, given = answer
    return getattr(est, method)() if given is None else getattr(est, method)(given)


def _generic_static(cls, name):
    import inspect
    return inspect.getattr_static(cls, name, _generic_MISSING)


def _generic_is_method(value):
    import inspect
    return (inspect.isroutine(value) or isinstance(value, (staticmethod, classmethod))
            or inspect.ismethoddescriptor(value) and not inspect.isdatadescriptor(value))


def _generic_properties(cls, settable):
    """The public property names of `cls` (setter required when `settable`), sorted, digests and records that are not
    arithmetic left out."""
    names = []
    for name in sorted(dir(cls)):  # driver-loop: over one class's public names
        if name.startswith("_") or name in _generic_DIGESTS or _generic_not_arithmetic(name):
            continue
        static = _generic_static(cls, name)
        if isinstance(static, property) and (not settable or static.fset is not None):
            names.append(name)
    return names


def _generic_attribute_names(est, cls):
    """Every public fitted attribute (a trailing `_`, not a method) and every public property of `est`, sorted."""
    names = set(_generic_properties(cls, settable=False))
    # the device-held attributes are read by name; a CPU fit stores them, a GPU fit makes them on that read
    names.update(_generic_DEVICE_HELD_ATTRIBUTES.get(cls.__name__, ()))
    for name in dir(est):  # driver-loop: over one fitted object's public names
        if (name.startswith("_") or not name.endswith("_") or name in _generic_DIGESTS
                or _generic_not_arithmetic(name) or name in _generic_ROUTE_RECORDS):
            continue
        static = _generic_static(cls, name)
        if static is not _generic_MISSING and _generic_is_method(static):
            continue
        names.add(name)
    return sorted(names)


def _generic_set_round_trip(est, name, out):
    """Read public `name`, set it to its own value, read it back (it must be the same), digest it into `out`."""
    try:
        value = getattr(est, name)
    except Exception as exc:  # noqa: BLE001 -- an unfitted read raises; the raise is the record
        out.append(_generic_tag(f"{name}: read raises {type(exc).__name__}"))
        return
    try:
        setattr(est, name, value)
    except Exception as exc:  # noqa: BLE001 -- a refused assignment is the record, unless it names the device
        words = _generic_words(exc)
        if "device" in words:
            raise
        out.append(_generic_tag(f"{name}: set raises {type(exc).__name__}"))
        return
    again = getattr(est, name)
    if not _generic_same(value, again):
        raise AssertionError(f"{name} set to its own value reads back a different {type(again).__name__}")
    out.append(_generic_tag(name))
    _generic_arrays(again, out)


def _generic_params_part(ml, where, name, cls, est, args, fixture, recipe=None):
    """generic-params: the class's parameter mechanisms on the unfitted object."""
    Xp, ycp, _yrp, _series, groups = fixture
    out = []
    if callable(getattr(est, "get_params", None)):
        shallow = est.get_params(deep=False)
        deep = est.get_params(deep=True)
        for label, params in (("shallow", shallow), ("deep", deep)):
            out.append(_generic_tag(f"<{label} {len(params)}>"))
            for key in sorted(params):  # driver-loop: over one class's parameters
                _generic_param_value(key, params[key], out)
        if callable(getattr(est, "set_params", None)):
            est.set_params(**shallow)
            _generic_expect_same(shallow, est.get_params(deep=False), "set_params to its own values")
            for key in sorted(shallow):  # driver-loop: over one class's numeric parameters
                changed = _generic_changed(key, shallow[key])
                if changed is None:
                    continue
                try:
                    est.set_params(**{key: changed})
                except Exception as exc:  # noqa: BLE001 -- a validated refusal is the record
                    words = _generic_words(exc)
                    if "device" in words:
                        raise
                    out.append(_generic_tag(f"{key}: set_params refuses {type(exc).__name__}"))
                    continue
                got = est.get_params(deep=False).get(key, _generic_MISSING)
                if got is _generic_MISSING or not _generic_same(got, changed):
                    raise AssertionError(f"set_params({key}=<changed {type(changed).__name__}>) does not read back")
                out.append(_generic_tag(f"{key}:changed"))
                _generic_arrays(got, out)
                est.set_params(**{key: shallow[key]})
            _generic_expect_same(shallow, est.get_params(deep=False), "set_params back to its own values")
        try:
            twin = _generic_make(ml, where, name, dict(shallow))
        except Exception as exc:  # noqa: BLE001 -- a class whose constructor refuses its own get_params
            words = _generic_words(exc)
            if "device" in words:
                raise
            out.append(_generic_tag(f"clone: constructor raises {type(exc).__name__}"))
        else:
            _generic_expect_same(shallow, twin.get_params(deep=False), "clone (rebuilt from get_params)")
            out.append(_generic_tag("clone"))
    for prop in _generic_properties(cls, settable=True):  # driver-loop: over one class's settable properties
        _generic_set_round_trip(est, prop, out)
    if _generic_static(cls, "__setattr__") is not object.__setattr__:
        for attr in sorted(k for k in getattr(est, "__dict__", {})
                           if not k.startswith("_") and not _generic_not_arithmetic(k)):
            _generic_set_round_trip(est, attr, out)  # driver-loop: over one object's public instance attributes
    if callable(getattr(est, "get_n_splits", None)):
        try:
            n = est.get_n_splits(Xp, ycp, groups)
        except Exception as exc:  # noqa: BLE001 -- a splitter that needs other inputs records its refusal
            words = _generic_words(exc)
            if "device" in words:
                raise
            out.append(_generic_tag(f"get_n_splits raises {type(exc).__name__}"))
        else:
            out.append(np.asarray([int(n)], dtype=np.int64))
    if not out:
        out.append(_generic_tag("<no parameter mechanism>"))
    return _h(*out)


def _generic_attrs_part(ml, where, name, cls, est, args, fixture, recipe=None):
    """generic-attrs: every public fitted attribute and property, by name and value."""
    out = []
    for attr in _generic_attribute_names(est, cls):  # driver-loop: over one fitted object's public attributes
        try:
            value = getattr(est, attr)
        except Exception as exc:  # noqa: BLE001 -- an attribute that does not apply raises; the raise is the record
            out.append(_generic_tag(f"{attr}: raises {type(exc).__name__}"))
            continue
        if _generic_is_method(value):
            continue
        keep = _generic_TIMED_RECORDS.get(attr)
        if keep is not None and isinstance(value, (tuple, list)):
            value = tuple(value[:keep])  # the arithmetic members only; the wall time is left out
        out.append(_generic_tag(attr))
        _generic_arrays(value, out)
    for attr in sorted(_generic_SIDE_RECORDS):  # driver-loop: over the side records (one today)
        if _generic_static(cls, attr) is _generic_MISSING:
            continue
        kind, on_cpu, _why = _generic_SIDE_RECORDS[attr]
        value = getattr(est, attr)   # a raise here is a failure of the side, never a record
        if type(value).__name__ != kind:
            raise AssertionError(f"side record {attr} reads a {type(value).__name__}, not a {kind}")
        if _lane_side() == "cpu" and value != on_cpu:
            raise AssertionError(f"side record {attr} reads {value!r} on the cpu side")
        out.append(_generic_tag(f"{attr}:<side record {kind}>"))
    if args is not None and callable(getattr(est, "get_feature_names_out", None)):
        try:
            names = est.get_feature_names_out()
        except Exception as exc:  # noqa: BLE001 -- the raise is the record
            out.append(_generic_tag(f"get_feature_names_out raises {type(exc).__name__}"))
        else:
            out.append(_generic_tag("get_feature_names_out"))
            _generic_arrays(np.asarray(names), out)
    if not out:
        out.append(_generic_tag("<no public attribute>"))
    return _h(*out)


def _generic_answer_method(est, args, Xp):
    """predict or transform where the object was fitted on rows; None otherwise (a recipe's fit of no arguments
    included)."""
    if not args or args[0] is not Xp:
        return None
    for method in ("predict", "transform"):
        if callable(getattr(est, method, None)):
            return method
    return None


def _generic_answers(est, args, Xp, recipe=None):
    """digest_ and the predict / transform answers (fitted on rows) or the recipe's answer, else the shallow parameters
    (not fitted), as one list of arrays."""
    out = [_generic_digest_bytes(est, "digest_")]
    call = _generic_answer(est, args, Xp, recipe)
    method = None if call is None else call[0]
    if method is not None:
        try:
            answer = _generic_call(est, call)
        except Exception as exc:  # noqa: BLE001 -- the raise is the record, and must be the copy's too
            out.append(_generic_tag(f"{method} raises {type(exc).__name__}"))
        else:
            out.append(_generic_tag(method))
            _generic_arrays(answer, out)
    elif callable(getattr(est, "get_params", None)):
        params = est.get_params(deep=False)
        for key in sorted(params):  # driver-loop: over one class's parameters
            _generic_param_value(key, params[key], out)
    return out


def _generic_pickle_part(ml, where, name, cls, est, args, fixture, recipe=None):
    """generic-pickle: pickle, deepcopy and clone-refit copies answer as the original does."""
    import copy
    import pickle
    Xp = fixture[0]
    twins, out = [], []
    # Every copy is taken from the freshly fitted state BEFORE the original answers: a model whose state moves as it
    # answers (its random draws continue) is then compared from the same state.
    for how in ("pickle", "deepcopy", "clone"):  # driver-loop: over the three copy mechanisms
        if how == "clone" and not callable(getattr(est, "get_params", None)):
            out.append(_generic_tag("clone: no get_params"))
            continue
        if how == "clone" and (recipe or {}).get("no_clone"):
            out.append(_generic_tag("clone: " + recipe["no_clone"]))
            continue
        try:
            if how == "pickle":
                twin = pickle.loads(pickle.dumps(est, protocol=pickle.HIGHEST_PROTOCOL))
            elif how == "deepcopy":
                twin = copy.deepcopy(est)
            else:
                twin = _generic_make(ml, where, name, dict(est.get_params(deep=False)))
        except Exception as exc:  # noqa: BLE001 -- a class that does not copy records it, unless it names the device
            words = _generic_words(exc)
            if "device" in words:
                raise
            out.append(_generic_tag(f"{how}: raises {type(exc).__name__}"))
            continue
        if how == "clone" and args is not None:
            _generic_refit(twin, args, recipe)   # as the original was fitted: a clone that cannot is a failure, never n/a
        twins.append((how, twin))
    base = _generic_answers(est, args, Xp, recipe)
    want = _h(*base)
    out.extend(base)
    for how, twin in twins:  # driver-loop: over the copies taken
        if _h(*_generic_answers(twin, args, Xp, recipe)) != want:
            call = _generic_answer(est, args, Xp, recipe)
            raise AssertionError(f"its {how} copy answers differently from the original (digest_ or "
                                 f"{call[0] if call else 'parameters'})")
        out.append(_generic_tag(how))
    return _h(*out)


def _generic_digest_part(ml, where, name, cls, est, args, fixture, recipe=None):
    """generic-digest: digest_ and training_digest_ of the fitted object, digest_ stable across reads and calls."""
    Xp = fixture[0]
    first = _generic_digest_bytes(est, "digest_")
    second = _generic_digest_bytes(est, "digest_")
    if _h(first) != _h(second):
        raise AssertionError("digest_ read twice gives two values")
    training = _generic_digest_bytes(est, "training_digest_")
    call = _generic_answer(est, args, Xp, recipe)
    method = None if call is None else call[0]
    out = [_generic_tag("digest_"), first, _generic_tag("training_digest_"), training]
    if method is not None and cls.__name__ not in _generic_DIGEST_MOVES_WHEN_USED:
        try:
            _generic_call(est, call)
        except Exception as exc:  # noqa: BLE001 -- the raise is the record
            out.append(_generic_tag(f"{method} raises {type(exc).__name__}"))
        else:
            if _h(_generic_digest_bytes(est, "digest_")) != _h(first):
                raise AssertionError(f"digest_ moves across one {method} call")
            out.append(_generic_tag(f"unmoved by {method}"))
    return _h(*out)


def _generic_has_params(cls):
    return (callable(getattr(cls, "get_params", None)) or callable(getattr(cls, "get_n_splits", None))
            or bool(_generic_properties(cls, settable=True))
            or _generic_static(cls, "__setattr__") is not object.__setattr__)


def _generic_has_digest(cls):
    return _generic_static(cls, "digest_") is not _generic_MISSING


def _generic_any(cls):
    return True


def _generic_run(ml, X, yc, yr, mechanism, group):
    """Every class of `group` that the mechanism applies to: build on this side, fit on the generic fixture where the
    mechanism reads a fit, and digest the mechanism's part per class."""
    lane_name = f"generic-{mechanism}-{group}"
    want, part_of, fit, unfitted_too = {
        "params": (_generic_has_params, _generic_params_part, False, False),
        "attrs": (_generic_any, _generic_attrs_part, True, True),
        "pickle": (_generic_any, _generic_pickle_part, True, True),
        "digest": (_generic_has_digest, _generic_digest_part, True, False),
    }[mechanism]
    side = _lane_side()
    fixture = _generic_fixture(X, yc, yr)
    classes = _generic_classes(group, want)
    if not classes and group not in _generic_EMPTY_OK:
        raise AssertionError(f"{lane_name}: the registry walk found no class in this group")
    # THE FITTING MECHANISM LANES DEAL THEIR CLASSES (lane verify-light-1, 2026-11-28; `_spread`, anchor 0): every
    # class is built, fitted and read on the `base` cell and on one of the other eight cells per side, not on all
    # nine; the mechanisms read (attributes, copies, digests) are the class's, not the fixture's pathology. `base`
    # runs every class (lane verify-strength-1, 2026-11-28) because a base-only verify is the default depth and must
    # reach every class, as it did before the deal. The unfitted params lanes keep every class on every cell (they cost no fit).
    run = _spread(classes, anchor=0) if fit else classes
    parts, failed = {}, []
    for where, name, cls in run:  # driver-loop: over the public classes of one group, one bounded unit each
        label = f"{where}.{name}" if where else name
        recipe = _generic_recipe(cls.__name__, *fixture[:3])
        cfix = _generic_class_fixture(fixture, recipe)
        one_sided = _generic_no_gpu_part(cls) if fit else None
        if one_sided is not None:
            # a class with no GPU implementation: the same one-sided part on both sides (`_generic_NO_GPU_SIDE`)
            parts[label] = one_sided
            continue
        est, args, why = _generic_prepare(ml, cfix, where, name, cls, fit, label, side, failed, group, recipe)
        if est is None and why is None:
            continue
        if why is not None:
            parts[label] = "n/a:generic-fixture: " + why
            if est is None or not unfitted_too:
                continue
            label = label + ".unfitted"
        try:
            parts[label] = part_of(ml, where, name, cls, est, args, cfix, recipe)
        except Exception as exc:  # noqa: BLE001 -- a broken round trip or a refusal of the side, collected below
            failed.append(f"{label}: {type(exc).__name__}: {_generic_words(exc)}")
    if failed:
        raise AssertionError(f"{lane_name} ({side} side): " + "; ".join(failed))
    parts["classes"] = _h(np.asarray([len(classes)], dtype=np.int64))
    return _fit(parts)


@lane("generic-params-prep")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "prep")


@lane("generic-params-decomp")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "decomp")


@lane("generic-params-linear")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "linear")


@lane("generic-params-kernel")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "kernel")


@lane("generic-params-trees")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "trees")


@lane("generic-params-neighbors")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "neighbors")


@lane("generic-params-cluster")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "cluster")


@lane("generic-params-sequence")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "sequence")


@lane("generic-params-series")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "series")


@lane("generic-params-survival")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "survival")


@lane("generic-params-survx")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "survx")


@lane("generic-params-stats")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "stats")


@lane("generic-params-causal")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "causal")


@lane("generic-params-seqmc")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "seqmc")


@lane("generic-params-randstreams")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "randstreams")


@lane("generic-params-geostat")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "geostat")


@lane("generic-params-nlme")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "nlme")


@lane("generic-params-tokenizer")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "tokenizer")


@lane("generic-params-msel")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "msel")


@lane("generic-params-other")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "params", "other")


@lane("generic-attrs-prep")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "prep")


@lane("generic-attrs-decomp")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "decomp")


@lane("generic-attrs-linear")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "linear")


@lane("generic-attrs-kernel")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "kernel")


@lane("generic-attrs-trees")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "trees")


@lane("generic-attrs-neighbors")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "neighbors")


@lane("generic-attrs-cluster")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "cluster")


@lane("generic-attrs-sequence")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "sequence")


@lane("generic-attrs-series")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "series")


@lane("generic-attrs-survival")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "survival")


@lane("generic-attrs-survx")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "survx")


@lane("generic-attrs-stats")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "stats")


@lane("generic-attrs-causal")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "causal")


@lane("generic-attrs-seqmc")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "seqmc")


@lane("generic-attrs-randstreams")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "randstreams")


@lane("generic-attrs-geostat")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "geostat")


@lane("generic-attrs-nlme")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "nlme")


@lane("generic-attrs-tokenizer")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "tokenizer")


@lane("generic-attrs-msel")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "msel")


@lane("generic-attrs-other")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "attrs", "other")


@lane("generic-pickle-prep")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "prep")


@lane("generic-pickle-decomp")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "decomp")


@lane("generic-pickle-linear")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "linear")


@lane("generic-pickle-kernel")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "kernel")


@lane("generic-pickle-trees")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "trees")


@lane("generic-pickle-neighbors")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "neighbors")


@lane("generic-pickle-cluster")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "cluster")


@lane("generic-pickle-sequence")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "sequence")


@lane("generic-pickle-series")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "series")


@lane("generic-pickle-survival")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "survival")


@lane("generic-pickle-survx")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "survx")


@lane("generic-pickle-stats")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "stats")


@lane("generic-pickle-causal")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "causal")


@lane("generic-pickle-seqmc")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "seqmc")


@lane("generic-pickle-randstreams")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "randstreams")


@lane("generic-pickle-geostat")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "geostat")


@lane("generic-pickle-nlme")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "nlme")


@lane("generic-pickle-tokenizer")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "tokenizer")


@lane("generic-pickle-msel")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "msel")


@lane("generic-pickle-other")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "pickle", "other")


@lane("generic-digest-prep")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "prep")


@lane("generic-digest-decomp")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "decomp")


@lane("generic-digest-linear")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "linear")


@lane("generic-digest-kernel")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "kernel")


@lane("generic-digest-trees")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "trees")


@lane("generic-digest-neighbors")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "neighbors")


@lane("generic-digest-cluster")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "cluster")


@lane("generic-digest-sequence")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "sequence")


@lane("generic-digest-series")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "series")


@lane("generic-digest-survival")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "survival")


@lane("generic-digest-survx")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "survx")


@lane("generic-digest-stats")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "stats")


@lane("generic-digest-causal")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "causal")


@lane("generic-digest-seqmc")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "seqmc")


@lane("generic-digest-randstreams")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "randstreams")


@lane("generic-digest-geostat")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "geostat")


@lane("generic-digest-nlme")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "nlme")


@lane("generic-digest-tokenizer")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "tokenizer")


@lane("generic-digest-msel")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "msel")


@lane("generic-digest-other")
def _(ml, X, yc, yr, Xh=None):
    return _generic_run(ml, X, yc, yr, "digest", "other")


_batch_decl("n/a:generic-mechanism (the lane walks every public class of one group through one shared mechanism: "
            "parameters, attributes, copies or digests; it has no out-of-sample probe of its own, and the batch part of "
            "each class is measured on that class's own lane)",
            "generic-params-prep", "generic-params-decomp", "generic-params-linear", "generic-params-kernel",
            "generic-params-trees", "generic-params-neighbors", "generic-params-cluster", "generic-params-sequence",
            "generic-params-series", "generic-params-survival", "generic-params-survx", "generic-params-stats",
            "generic-params-causal", "generic-params-seqmc", "generic-params-randstreams", "generic-params-geostat",
            "generic-params-nlme", "generic-params-tokenizer", "generic-params-msel", "generic-params-other",
            "generic-attrs-prep", "generic-attrs-decomp", "generic-attrs-linear", "generic-attrs-kernel",
            "generic-attrs-trees", "generic-attrs-neighbors", "generic-attrs-cluster", "generic-attrs-sequence",
            "generic-attrs-series", "generic-attrs-survival", "generic-attrs-survx", "generic-attrs-stats",
            "generic-attrs-causal", "generic-attrs-seqmc", "generic-attrs-randstreams", "generic-attrs-geostat",
            "generic-attrs-nlme", "generic-attrs-tokenizer", "generic-attrs-msel", "generic-attrs-other",
            "generic-pickle-prep", "generic-pickle-decomp", "generic-pickle-linear", "generic-pickle-kernel",
            "generic-pickle-trees", "generic-pickle-neighbors", "generic-pickle-cluster", "generic-pickle-sequence",
            "generic-pickle-series", "generic-pickle-survival", "generic-pickle-survx", "generic-pickle-stats",
            "generic-pickle-causal", "generic-pickle-seqmc", "generic-pickle-randstreams", "generic-pickle-geostat",
            "generic-pickle-nlme", "generic-pickle-tokenizer", "generic-pickle-msel", "generic-pickle-other",
            "generic-digest-prep", "generic-digest-decomp", "generic-digest-linear", "generic-digest-kernel",
            "generic-digest-trees", "generic-digest-neighbors", "generic-digest-cluster", "generic-digest-sequence",
            "generic-digest-series", "generic-digest-survival", "generic-digest-survx", "generic-digest-stats",
            "generic-digest-causal", "generic-digest-seqmc", "generic-digest-randstreams", "generic-digest-geostat",
            "generic-digest-nlme", "generic-digest-tokenizer", "generic-digest-msel", "generic-digest-other")
