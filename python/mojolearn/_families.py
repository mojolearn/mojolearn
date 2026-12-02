# SPDX-License-Identifier: Apache-2.0
"""Per-family import on first use (lane lazy-family-import, 2026-11-12).

`import mojolearn` loads the core only: the tokenizer host unit, which carries
the compiled descriptors, the `Array` helpers of the base binding, and the
process metadata (`numeric_mode`, `vendor`, numeric profiles). Every other
family module is imported when a public name of it is first touched (the
package `__getattr__`, `_LAZY_NAMES` in `__init__.py`) or when it is imported
by name (`from mojolearn.linear_model import Ridge`). The module's own
import-time connections run unchanged at that import and write their
`_native_loaded_modules.CONNECTIONS` records; its native units load then.

After the outermost import of a package module completes, `connect_loaded()`
runs the package's class connections (constructors, attribute slots,
parameter schemas, cross-validation schemas, storage layouts) over the classes
that are loaded and not yet connected, in the order the package used to run
them once at the end of `import mojolearn`. A class is connected once; a later
family load never re-snapshots an already connected class.

`load_all()` imports every family the package used to import eagerly and loads
every unit the selector used to load, then connects them in one pass: the
loaded set before this lane. `python -m mojolearn` (verify and the other
commands) and every worker process call it first.
"""
import importlib
import importlib.machinery
import sys
import threading
from types import ModuleType

_PKG = __name__.rpartition(".")[0]

#: Every module `__init__.py` imported eagerly before this lane, in that order.
#: `load_all()` imports exactly these (the names that were lazy before, such as
#: the CPU inference modules and the NumPy sequence models, stay lazy).
EAGER_BEFORE = (
    "model_selection", "cluster", "decomposition", "density", "ensemble", "extratrees",
    "preprocessing", "linear_model", "neighbors", "randomforest", "linalg", "lowbit", "models",
    "_metrics_impl", "metrics", "_hierarchy_impl", "_iforest_impl", "_solver_impl", "_spectral_impl",
    "manifold", "umap", "neural_network", "_svm_impl", "svm", "_arima_impl", "_tsa_impl",
    "lm_corpus", "_cholesky_impl", "kernel_methods", "mixture", "hdbscan", "resample",
    "_ivf_impl", "embedding", "_gp_impl", "_gpc_impl", "_training_impl", "training", "mamba",
    "_mamba_impl", "transformer", "_transformer_impl", "parallel_training",
    "parallel_classical", "parallel_ensemble",
    "parallel_forecasting", "parallel_gaussian_process", "parallel_graph", "parallel_ivf",
    "parallel_model_selection", "parallel_neighbors", "parallel_neighbors_reference",
    "parallel_preprocessing", "_expansion_linear", "_expansion_cluster", "_expansion_neighbors",
    "_expansion_decomp", "_expansion_prep",
    # the modules `_expansion_prep` was split into (lane py-algo-b), in its
    # owners' connection order: the door resolves names lazily
    "_prep_common", "_prep_maxabs", "_prep_robust", "_prep_stateless", "_prep_encode", "_prep_classify",
    # lane sc-scrublet-1: Scrublet's connections (the PCA and k-NN bindings its fit calls)
    "_prep_scrublet",
    # lane scorecard-1: the scorecard and inference functions
    "_prep_scorecard",
    # the modules `_expansion_decomp` and `_expansion_cnn` were split into (lanes py-algo-b2, b3): their doors
    # resolve names lazily, so `load_all()` names each module to load every class
    "_decomp_common", "_decomp_manifold", "_decomp_ipca", "_decomp_jl", "_decomp_dl", "_decomp_pls", "_decomp_mcd",
    "_decomp_als", "_decomp_linalg", "_decomp_owner",
    "_expansion_sequence", "_expansion_trees",
    "_expansion_cnn", "_cnn_common", "_cnn_layers", "_cnn_classifier", "_cnn_graph",
    "_expansion_ann", "_expansion_metrics",
    # lane survival-2: the survival door and the modules its names live in
    "_expansion_survival", "_survival", "_survival_cox", "_survival_metrics",
    # lane stats-kit-2: the statistics door and the module its names live in
    "_expansion_stats", "_stats",
    # imported by the package's class connections before this lane
    "tree", "_gbdt_adapters", "_forest_protocol", "_classical_host", "_umap_impl",
    # `_classical_host` held every family's host classes until lane
    # host-glue-split-1 (2026-11-28); the family host modules it was split into,
    # so `load_all()` still loads the set it loaded
    # (`_host_common.FAMILY_MODULES`, the same names in the same order).
    "_host_linear", "_host_decomp", "_host_cluster", "_host_kernel", "_host_trees", "_host_linalg",
    "_host_neighbors", "_host_series", "_host_manifold", "_host_prep", "_host_solver", "_host_neural",
    # lane gbdt-import-1: ImportedTreeModel (a lazy name; `load_all()` loads its module)
    "_trees_import",
    # lane fft-1 (2026-11-29): `mojolearn.fft` is lazy in `import mojolearn`; `load_all()` (verify) loads it
    "fft",
    # lane nlme-2 (2026-11-29): NonlinearMixedEffects is lazy too; `load_all()` loads it (lane pkpd-unify-1:
    # its module is `_pmx_estimator`, reached as mojolearn.pharmacometrics.NonlinearMixedEffects)
    "_pmx_estimator",
    # the new families (registered by lane nf-integrate-1, 2026-12-01): lazy in `import mojolearn`; `load_all()`
    # (verify) loads each module, and the door-routed families' doors and the modules their names live in
    "randstreams", "_expansion_randstreams", "statespace", "seqmc", "_expansion_seqmc", "_seqmc_hmm", "_seqmc_pf",
    "_signal_api", "astro", "mcrisk", "optimize", "survx", "mixedmodels", "causal", "_expansion_causal",
    "conformal", "_conformal_estimators", "bayes", "pharmadev", "chem", "geostat", "pde", "medimg",
    # lane nf-neural-ops (2026-12-01): mojolearn.neuralops is lazy in import mojolearn; load_all() (verify) loads it
    "neuralops",
    # lane untangle-loads (2026-12-02): `mojolearn.models` binds ParallelCausalLM, Tokenizer and PATTERNS on first
    # touch; load_all() (verify) loads the two modules the package init used to import
    "models.parallel_causal_lm", "models.tokenizer",
)

#: The expansion doors (host_surface.EXPANSION_LANES order). Each one's
#: `__all__` must be exactly the names `_LAZY_NAMES` routes to it; checked when
#: the door loads, so a drift or a name claimed by two doors refuses by name.
EXPANSION_DOORS = (
    "_expansion_linear", "_expansion_cluster", "_expansion_neighbors", "_expansion_decomp",
    "_expansion_prep", "_expansion_sequence", "_expansion_trees", "_expansion_cnn",
    "_expansion_ann", "_expansion_metrics",
    "_expansion_survival",  # lane survival-2
    "_expansion_stats",  # lane stats-kit-2
    "_expansion_randstreams", "_expansion_seqmc", "_expansion_causal",  # nf-integrate-1 (2026-12-01)
)

#: The doors that import nothing at their top and whose module `__getattr__`
#: only imports the module that defines a name (lanes py-algo-b, b3,
#: survival-2, stats-kit-2): the package resolves their names through
#: `import_attr`, one connection pass for the door and that module (lane
#: perf-fix-12b, re-applied by lane perf-leftovers-1 with the survival and
#: statistics doors, which have the same shape). `_expansion_sequence` is not
#: one: its `__getattr__` connects the loaded module's classes itself and
#: relies on the pass of that module's own import having run first.
SPLIT_DOORS = frozenset((
    "._expansion_prep", "._expansion_decomp", "._expansion_cnn", "._expansion_survival", "._expansion_stats",
    "._expansion_randstreams", "._expansion_seqmc", "._expansion_causal",  # nf-integrate-1: the same split shape
))

#: Connections that join two families: when the key is loaded, the values are
#: imported too, before the class connections run (`_import_dependencies`,
#: repeated until a pass imports nothing new). Each entry names the module
#: whose import writes what the key family's native boundary reads; the
#: populator -> consumer map (lane lazy-import-fix, 2026-11-12):
#: - `_expansion_linear`, `linear_model`, `svm` -> `_trees_stacking`, `_trees_calibration`,
#:   `_trees_multioutput`, `_trees_explainers`: the tree meta-estimators' default member
#:   estimators (Ridge, LogisticRegression, LinearSVC) and the linear-predict identity
#:   (PermutationExplainer); keyed on those parts, not on the tree door (lane untangle-loads).
#: - `models` (models/causal_lm.py `_connect_causal_native`) -> the neural block
#:   modules: it writes `_native_neural_bridge.RUNTIME/CONTEXT`; importing it
#:   after the block modules finish keeps the connection at family import
#:   without the neural_inference -> _transformer_impl -> models cycle.
#: - `mixture` -> `_expansion_cluster`: `family_mix_ctypes`, `family_mix_inits`
#:   (BayesianGaussianMixture, bindings/mixture_public_native_pack.mojo:658).
#: - `neighbors` -> `_expansion_neighbors`: `host_archive_neighbor_metrics`,
#:   `host_archive_unsupported_metrics`, `family_xn_radius_attributes` (the k-NN
#:   metric resolution of LOF / label propagation, bindings/neighbors_knn_native_door.mojo:550);
#:   `_ivf_impl` -> `_expansion_neighbors`: `family_xn_ann_ivf_metrics`,
#:   `family_xn_ann_ivf_mode_codes` (bindings/neighbors_ann_native_door.mojo:194).
#: - `_gpc_impl` -> `_gp_impl`: `family_gp_binary_laplace`, `family_gp_binary_namespace`
#:   (every GP fitted-state admission, bindings/gp_svm_gp_state_door.mojo:117).
#: - `_expansion_metrics` -> `model_selection`: `family_metrics_prog_context`,
#:   `family_metrics_undefined` (scorers and score methods,
#:   bindings/metrics_program_door.mojo:84, bindings/metrics_native_support_door.mojo:125);
#:   an estimator class without model selection loads it through the
#:   estimator hub (`_connect_pass`).
#: - `model_selection` -> `_expansion_linear`, `_expansion_prep`, `_expansion_trees`
#:   (lane py-tables-1, 2026-11-28): model selection's own tables, written at
#:   its import (`family_msel_classes`, `_scorers`, `_scorer_class`, `_x_trees`,
#:   `_splitter_layouts`, `_search_layouts`, `_metric_plans`, `_codes`, `_miss`,
#:   `_resident_class`, `_door`, `_schema`, `_arena_io`, the parallel CV
#:   metadata), are read by the CV estimators' doors (RidgeCV, LassoCV,
#:   ElasticNetCV, LogisticRegressionCV: bindings/x_linear_cv_unpack.mojo,
#:   providers/python/member_xlinear_boundary_door.mojo -> msel_split_door), the
#:   prep owners (RFE, RFECV, SelectFromModel, IterativeImputer, TargetEncoder:
#:   bindings/prep_native_estimator_door.mojo, prep_select_native_door.mojo) and
#:   the tree meta-estimators (stacking, calibration, explainers:
#:   bindings/trees_public_meta_door.mojo:3871 `family_msel_arena_io`,
#:   trees_agnostic_native_door.mojo, trees_meta_validate_unpack.mojo), the three
#:   families whose estimators take `cv=` or `scoring=`. Every other family reads
#:   only the estimator hub's keys, which the connection pass writes without
#:   importing model selection.
#: - `linear_model` -> `_prep_encode` (merge-wave-9, 2026-11-29): the default
#:   LogisticRegression member of rank_genes_groups(method='logreg')
#:   (`_prep_encode._connect_rank_logreg`, read by
#:   bindings/prep_rank_logreg_door.mojo `_template`), built by the hub's pass
#:   after its constructor is connected, as the trees' default members are.
#: The classifier label keys and the CV fast masks are written where their
#: context is created (`_native_family_bridge.shared_context`,
#: `_native_msel_dispatch.connect`), so they need no entry here.
DEPENDS = {
    # lane untangle-loads (2026-12-02): keyed on the tree parts that read what the values write (the default
    # members: stacking, calibration, multioutput; the linear-predict identity and the CV tables: explainers,
    # stacking, calibration), not on the tree door, which every tree part imports: through the door a forest
    # or a single tree reached the linear model, SVM and model selection modules. The door loads every part,
    # so the process imports the same modules at the same pass.
    "_trees_stacking": ("_expansion_linear", "linear_model", "svm", "model_selection"),
    "_trees_calibration": ("_expansion_linear", "linear_model", "svm", "model_selection"),
    "_trees_multioutput": ("_expansion_linear", "linear_model", "svm", "model_selection"),
    "_trees_explainers": ("_expansion_linear", "linear_model", "svm", "model_selection"),
    "_expansion_linear": ("model_selection",),
    "_prep_encode": ("model_selection", "linear_model"),
    "neural_inference": ("models",),
    "_transformer_impl": ("models",),
    "_mamba_impl": ("models",),
    "_expansion_cluster": ("mixture",),
    "_expansion_neighbors": ("neighbors", "_ivf_impl"),
    "_gp_impl": ("_gpc_impl",),
    "model_selection": ("_expansion_metrics",),
    # lane cov-nf-c (2026-12-01, GPU-gap round): the causal fits are the linear family's members, connected in the
    # hub's pass (python/mojolearn/_causal_door.py `_connect_members`)
    "causal": ("model_selection", "linear_model"),
}
# tools/lane_select.py reads this literal (`_family_dependency_paths`, lane
# hub-reach-1, 2026-11-28): a lane that reaches a key module reaches each of
# its values whole, as `_import_dependencies` imports them. Keep it a literal
# dict of string tuples.

#: Connections a family module enters at its import, run by the estimator
#: hub's pass after every constructor is connected (`after_constructors`), in
#: the order they were entered. Each is a family's own function: the family's
#: import names it, so tools/lane_select.py charges what it runs to the lanes
#: that import that family, never to `import mojolearn` (lane hub-reach-1).
AFTER_CONSTRUCTORS = []


def after_constructors(connect):
    """Enter `connect` (called with no argument) in the estimator hub's pass,
    after every constructor connection; once, at the caller's import."""
    if connect not in AFTER_CONSTRUCTORS:
        AFTER_CONSTRUCTORS.append(connect)

_STATE = threading.local()        # per-thread import depth and pass flag
_LOCK = threading.RLock()         # one connection pass at a time
_SUSPENDED = [False]              # load_all imports first, connects once
_CORE = set()                     # modules loaded by `import mojolearn` itself
_CHECKED_DOORS = set()
_HUB_NEEDED = [False]             # an estimator class is loaded (`_hub_needed`); never goes back


def loaded(name):
    """The package module `name` if it is imported, else None (never imports)."""
    module = sys.modules.get(_PKG + "." + name)
    return module if type(module) is ModuleType else None


def _package_modules():
    prefix = _PKG + "."
    return frozenset(name for name, module in tuple(sys.modules.items())  # glue: loaded module names
                     if name.startswith(prefix) and type(module) is ModuleType)


def _depth():
    return getattr(_STATE, "depth", 0)


class _CountingLoader:
    """Wraps a package source module's loader: when the outermost package
    import finishes, the class connections run over what it loaded."""

    def __init__(self, loader):
        self._loader = loader

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        depth = _depth()
        if depth == 0:
            _arm_import_layouts()
        _STATE.depth = depth + 1
        try:
            self._loader.exec_module(module)
        finally:
            _STATE.depth = depth
        if depth == 0 and not getattr(_STATE, "in_pass", False) and not _SUSPENDED[0]:
            if getattr(_STATE, "hold", False):
                _STATE.pending = True  # `import_attr` runs the one pass after its attribute read
            else:
                connect_loaded()


def import_attr(where, name):
    """`getattr(import_module(where, package), name)` as ONE outermost import
    (lane perf-fix-12b, 2026-11-29). A split door (`SPLIT_DOORS`) imports
    nothing at its top and imports the module that defines a name at its
    first read (its module `__getattr__`), so the package's first touch of a
    lazy name imported two modules one after the other, each the outermost
    import, and ran two connection passes where the one door file did one.
    Here the pass a completed outermost import would run is held until the
    attribute is read, then run once over both modules; nothing imported, no
    pass, as before."""
    if _depth() or getattr(_STATE, "hold", False):
        # inside an import or another `import_attr`: the outer one connects
        return getattr(importlib.import_module(where, _PKG), name)
    _STATE.hold = True
    _STATE.pending = False
    try:
        return getattr(importlib.import_module(where, _PKG), name)
    finally:
        _STATE.hold = False
        if _STATE.pending:
            # also when the second import raised: the first one's pass runs, as it did
            _STATE.pending = False
            connect_loaded()


class _FamilyFinder:
    """First-touch finder for the package's own Python modules. It finds
    nothing itself: it asks the finders behind it and wraps the loader."""

    _WRAPPED = (importlib.machinery.SourceFileLoader, importlib.machinery.SourcelessFileLoader)

    def find_spec(self, fullname, path, target=None):
        if not fullname.startswith(_PKG + "."):
            return None
        rest = fullname[len(_PKG) + 1:]
        if rest.startswith(("tests", "_sets.", "_host.")) or rest.rpartition(".")[2].startswith("_mojolearn"):
            return None
        for finder in tuple(sys.meta_path):  # glue: the interpreter's import finders, in order
            if finder is self:
                continue
            find = getattr(finder, "find_spec", None)
            if find is None:
                continue
            spec = find(fullname, path, target)
            if spec is None:
                continue
            if isinstance(spec.loader, self._WRAPPED):
                spec.loader = _CountingLoader(spec.loader)
            return spec
        return None


_FINDER = _FamilyFinder()


def install(package):
    """Called once at the end of `__init__.py`: record the core, install the
    first-touch finder and connect the core's classes."""
    from . import _mode  # noqa: F401 - the shared mixins are core, not a family
    _CORE.update(_package_modules())
    _CORE.add(__name__)
    if _FINDER not in sys.meta_path:  # glue: the import finders
        sys.meta_path.insert(0, _FINDER)
    connect_loaded()


def _arm_import_layouts():
    # The classical layouts taken while a family imports are rebound once
    # after its installers (_native_classical_bridge.refresh_installed_members).
    bridge = loaded("_native_classical_bridge")
    if bridge is not None:
        bridge.arm_import_layouts()


def _check_doors(package):
    # glue: once per expansion door, when it loads: its `__all__` is exactly
    # the names the package routes to it (no drift, no name in two doors).
    table = vars(package)["_LAZY_NAMES"]
    for door in EXPANSION_DOORS:  # glue: the fixed door inventory
        if door in _CHECKED_DOORS:
            continue
        module = loaded(door)
        if module is None:
            continue
        exported = tuple(vars(module).get("__all__", ()))
        routed = tuple(name for name, where in table.items() if where == "." + door)  # glue: the door's routed names
        if sorted(exported) != sorted(routed):
            raise ImportError(f"mojolearn: {module.__name__} exports {sorted(set(exported) ^ set(routed))!r}, "
                              "which the package routes elsewhere or not at all; a public name belongs "
                              "to one door (_LAZY_NAMES in mojolearn/__init__.py)")
        _CHECKED_DOORS.add(door)


def _hub_needed():
    # glue: estimator classes (anything with get_params) outside the core need
    # the estimator hub: the model-selection owner's native entry and the
    # shared context that carries the estimator ABI registry every parameter
    # setter and constructor connection reads (`_estimator_hub`). Model
    # selection's own module is not the hub (lane py-tables-1, 2026-11-28).
    # Once an estimator class is loaded the answer stays yes (a module is not
    # unloaded), so later passes do not walk every loaded module and attribute
    # again (lane host-owner-load-1, 2026-11-28); a no is recomputed, because a
    # family may enter a class into an already scanned module.
    if _HUB_NEEDED[0]:
        return True
    for name in _package_modules() - _CORE:  # glue: loaded non-core modules
        module = sys.modules[name]
        if name.startswith(_PKG + ".tests"):
            continue
        for value in tuple(vars(module).values()):  # glue: exact class identities defined by this module
            if (type(value) is type and vars(value).get("__module__") == name
                    and any("get_params" in vars(base) for base in type.__dict__["__mro__"].__get__(value))):
                _HUB_NEEDED[0] = True
                return True
    return False


def _estimator_hub():
    """`(entry, context)` of the estimator hub: the compiled model-selection
    owner's entry and the family owners' shared context, the same two objects
    `model_selection._NATIVE` and `model_selection._NATIVE_CONTEXT` are
    (`_native_model_selection_bridge.connect`). Connecting them loads the
    model-selection owner's host image, as importing model selection did, and
    imports no family module: model selection itself loads when it is
    imported or when a family that reads its tables is (`DEPENDS`)."""
    from . import _native_model_selection_bridge
    return _native_model_selection_bridge.connect()


def _import_dependencies():
    for name, needs in DEPENDS.items():  # glue: the fixed cross-family joins
        if loaded(name) is not None:
            for need in needs:  # glue: fixed dependency modules
                if loaded(need) is None:
                    importlib.import_module(_PKG + "." + need)


def _connect_pass(package):
    """The package's class connections over every loaded, unconnected class,
    in the order `__init__.py` ran them once before this lane."""
    from . import _mode
    _check_doors(package)
    _import_dependencies()
    hub = _hub_needed()
    if hub and loaded("_metrics_common") is None:
        # The metrics tables every score method reads: the x_metrics program
        # runner (`_PROG_CONTEXT`, `family_metrics_prog_context`), the warning
        # class (`family_metrics_undefined`) and the metrics binding's
        # connection. A family's `score` runs in its own owner and calls no
        # metrics door, so the hub loads the tables only (lane hub-reach-2,
        # 2026-11-28): `_metrics_impl`, which it imported before, also
        # connects the metric functions' door and loads every metric module.
        # A plain relative import, which tools/lane_select.py reads.
        from . import _metrics_common  # noqa: F401 - its import connects the metrics tables
    hub_entry, hub_context = _estimator_hub() if hub else (None, None)
    if hub:
        # The DeviceRows / DeviceCache / resident() door, connected at the
        # import that loads the first estimator family as model selection's
        # import used to connect it (once; `_native_arena_rows.connect`).
        from ._native_arena_rows import connect as _connect_arena_rows
        _connect_arena_rows()
        # wave5-audit (2026-11-28): the shared label steps' context (the GPU
        # base binding, the metrics tables, the label type metadata:
        # `_native_labels_bridge.label_context`), which model selection's
        # import merged into this shared context (`_native_msel_inputs.connect`)
        # when it was the hub. Without it a family on this context that does
        # not import model selection or neighbors (LinearSVC's labels,
        # bindings/svc_linear_boundary_unpack.mojo; Harmony's covariates) took
        # the label input step instead of the native buffer encode
        # (bindings/classical_labels_door.mojo `classical_encode_labels`), and
        # `labels_table` found no `labels_bindings`. Once, at the first pass.
        if type(hub_context) is dict and "labels_base_binding" not in hub_context:
            from ._native_labels_bridge import label_context as _label_context
            hub_context.update(_label_context())

    # CPU categorical GradientBoosting prediction is a native tree operation
    # too; connect its fixed host metadata once the tree owner is loaded.
    trees_bridge = loaded("_native_trees_bridge")
    if trees_bridge is not None:
        trees_bridge.connect_cpu_prediction()

    # Field-only constructors must precede every method/storage identity snapshot.
    from ._native_linear_constructors import (collect as _collect_linear_constructors,
                                              install as _install_linear_constructors,
                                              connect as _connect_linear_constructors)
    _collect_linear_constructors()
    _install_linear_constructors()
    # Full-reset setters precede every class-layout snapshot; the linear subset keeps its separate contract.
    from ._native_full_reset_params import (collect as _collect_full_reset_params,
                                            install as _install_full_reset_params,
                                            connect as _connect_full_reset_params)
    _collect_full_reset_params()
    _install_full_reset_params()
    # Field-only declared prep/decomp constructors precede every class-layout snapshot too.
    from ._native_declared_constructors import (collect as _collect_declared_constructors,
                                                install as _install_declared_constructors,
                                                connect as _connect_declared_constructors)
    _collect_declared_constructors()
    _install_declared_constructors()
    # `device=` on every class whose constructor is still the shared wrapper
    # (the installers above took the compiled constructors): before the
    # refresh and every snapshot below, which then record the final __init__.
    _mode.install_device()
    # One row of the device table for every class that takes `device=`,
    # whatever its base (the prep, decomp and sequence bases have no class
    # statement hook): before any constructor of the pass can be called.
    from ._device_table import record_loaded as _record_device_classes
    _record_device_classes(_PKG)
    # Layouts connected at module import (neighbor queries, host inference, ...)
    # predate the installers above: rebind their replaced __init__/set_params.
    from ._native_classical_bridge import refresh_installed_members as _refresh_installed_members
    _refresh_installed_members()

    # CV's fixed native estimator ABIs after every public class exists.
    from ._native_mode_metadata import connect_classes as _connect_mode_metadata_classes
    _connect_mode_metadata_classes(_mode._MODE_METADATA_CONTEXT, package)
    # Native attribute slots precede the estimator and parameter layout snapshots.
    from ._native_public_attributes import connect_classes as _connect_public_attributes
    _connect_public_attributes(package)

    if hub:
        from ._native_msel_dispatch import connect as _connect_native_cv
        _connect_native_cv(hub_context, package)
        # The prep owners (RFE, IterativeImputer, TargetEncoder's cv splitter)
        # reach a wrapped estimator or splitter through the same compiled
        # model-selection entry and plan table (bindings/prep_native_estimator_door.mojo).
        # `_ENCODE_CONTEXT` is `_prep_encode`'s (lane py-algo-b split the prep
        # door): read only when that module is loaded; through the door it
        # would import encode, classify and stateless here.
        prep = loaded("_prep_encode")
        trees = loaded("_expansion_trees")
        # Lane w3f2-rfe (failures row C): a META estimator's admission hands its own plan context down the
        # work-list (providers/python/member_ensemble_boundary_door.mojo: a search's is model selection's,
        # a forest's or a booster's a private copy of its family context, taken at its connection), and
        # every nested estimator is looked up through THAT context. Only the encode and trees contexts were
        # connected, so RFE over a search (or any meta inside a meta) raised "the native estimator plans are
        # not connected". Every registered plan's context carries the same entry and plan table: connected
        # here, once per pass, never per call. Model selection's own context gets the entry only: it IS the
        # plan table (bindings/prep_native_estimator_door.mojo `prep_native_context` answers it itself), so
        # it never holds a reference to itself.
        owners = [hub_context]
        owners += [plan.get("context") for plan in hub_context.get("family_msel_estimators", {}).values()]  # glue: registered plan contexts, once per connection pass
        if prep is not None:
            owners.append(prep._ENCODE_CONTEXT)
        if trees is not None:
            owners.append(trees._TREES_CONTEXT)
        for owner in owners:  # glue: fixed connection metadata, once per connection pass
            if type(owner) is not dict:
                continue
            owner["native_estimator_entry"] = hub_entry
            if owner is not hub_context:
                owner["native_estimator_context"] = hub_context
        # A search clones a built-in learning-rate schedule parameter through the optimizer owner's compiled
        # getstate / setstate (bindings/msel_estimator_native_door.mojo `msel_clone_parameter`; lane w3f2-rfe).
        training = loaded("_training_impl")
        if training is not None:
            hub_context.update(family_msel_schedule_entry=training._OPT_NATIVE,
                               family_msel_schedule_context=training._OPT_CONTEXT)
        if trees is not None:
            # PermutationExplainer's resident linear route recognizes this
            # library's linear predict by identity (bindings/trees_agnostic_native_door.mojo).
            linear = loaded("_expansion_linear")
            trees._TREES_CONTEXT["trees_linear_predict"] = linear._LinearRegressorMixin.__dict__["predict"]
        # Parameter-read schemas capture the final built-in installers' method
        # and descriptor identities; the connection changes only this private plan table.
        from ._native_params_setter import connect as _connect_params_setter
        _connect_params_setter(hub_context, _mode._PARAMS_METADATA_CONTEXT)

    from ._native_params_metadata import connect_classes as _connect_params_metadata_classes
    _connect_params_metadata_classes(_mode._PARAMS_METADATA_CONTEXT, package)

    if hub:
        from ._native_declared_params import connect as _connect_declared_params, CONTEXT as _declared
        _connect_declared_params(package, hub_context, _mode._PARAMS_METADATA_CONTEXT)
        # Complete constructor ownership only after the native setter layouts exist.
        from ._native_params_setter import _CONTEXT as _setters
        _connect_linear_constructors(_setters)
        # Connect full-reset ownership and nested routes after all getter/setter plans.
        _connect_full_reset_params(_mode._PARAMS_METADATA_CONTEXT, _setters, _declared, hub_context)
        # Declared-family constructors release overwritten values under the declared setter's admission.
        _declared_constructor_setters = _declared
        _connect_declared_constructors(_declared_constructor_setters)

    # Snapshot family storage after every native constructor/attribute installer.
    from ._native_family_layouts import connect as _connect_family_layouts
    _connect_family_layouts(package)

    if hub:
        # Default member estimators are constructed only after every constructor above is connected.
        # The trees' defaults (`_native_msel_prep.connect_estimator_defaults`) are entered here by the
        # imports of the tree parts that read them (`_trees_stacking`, `_trees_calibration`,
        # `_trees_multioutput`; lane hub-reach-1, then lane untangle-loads): this module names no family's
        # function, so `import mojolearn` does not reach the linear model and SVM modules it builds.
        for connect_defaults in tuple(AFTER_CONSTRUCTORS):  # glue: the connections families entered, once per pass
            connect_defaults()

    # The public parallel drivers' class/storage snapshots are taken last:
    # every class connection above precedes them, so a correct call is not
    # refused as a changed hook.
    # Lane hub-reach-1 (2026-11-28): read the plan registry only when a
    # parallel driver module or a family's plan rows imported it; `refresh`
    # returns at once while no driver has connected (no `parallel_public`
    # key, which only `_native_parallel_public.connect` writes), so the work is
    # the same, and `import mojolearn` no longer names the parallel family's
    # module (tools/lane_select.py `package_import_time_closure`).
    family_bridge = loaded("_native_family_bridge")
    context = vars(family_bridge).get("_CONTEXT") if family_bridge is not None else None
    parallel_public = loaded("_native_parallel_public")
    if type(context) is dict and parallel_public is not None:
        parallel_public.refresh(context)


def connect_loaded():
    """Run the class connections until no connection imports another module."""
    if getattr(_STATE, "in_pass", False) or not _CORE:
        return
    package = sys.modules[_PKG]
    with _LOCK:
        _STATE.in_pass = True
        try:
            while True:  # glue: until a pass imports nothing new (a fixed point)
                before = _package_modules()
                _connect_pass(package)
                if _package_modules() == before:
                    break
        finally:
            _STATE.in_pass = False


def load_all():
    """Import every family `import mojolearn` used to import, load every unit
    the selector used to load, and connect them: the pre-lane loaded set."""
    from . import _backend
    # Every runtime owner first, in the manifest's order: the connected set of
    # the shared host owner's load before lane host-owner-load-1 (a family
    # module now connects its own owner at its import, `connect_owners`).
    from ._host_import_aliases import connect_all as _connect_all_owners
    _connect_all_owners()
    _SUSPENDED[0] = True
    try:
        for name in EAGER_BEFORE:  # glue: the fixed pre-lane import order
            importlib.import_module(_PKG + "." + name)
    finally:
        _SUSPENDED[0] = False
    connect_loaded()
    _backend.load_everything()
    public = loaded("_native_backend_public")
    if public is not None:
        public.refresh()


def loaded_units():
    """{member module name: realpath of the native file it was loaded from}
    for every loaded native binding (canonical, tier set and host). A unit is
    one native file; several members can share one (`_merged.py`)."""
    import os
    out = {}
    prefix = _PKG + "."
    for name, module in tuple(sys.modules.items()):  # glue: loaded module inventory
        if not name.startswith(prefix) or not name.rpartition(".")[2].startswith("_mojolearn"):
            continue
        path = vars(module).get("__file__") if type(module) is ModuleType else None
        if path and path.endswith((".so", ".dylib", ".pyd")):
            out[name] = os.path.realpath(path)
    return out
