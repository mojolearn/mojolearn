# SPDX-License-Identifier: Apache-2.0
"""Import-time connection of the compiled tree-ensemble owner.

The public `fit`, `predict`, `predict_proba` and `score` methods of the
forests (RandomForest*, ExtraTrees*, DecisionTree*) and the other tree
ensembles are one call each into the compiled classical owner
(`bindings/classical_native_pack.mojo`, operations `trees_*`, implemented in
`bindings/trees_public_*.mojo`). That native operation validates the
parameters, reads X and y, encodes the labels, checks the weights, chooses
the fit entry and the inference engine, launches the kernels and assigns the
fitted state.

Python here only connects fixed metadata once, at import: the shared
context, the compiled entry points of every tree binding in both numeric
modes, the base binding's input helpers, and the classes the owner serves.
Nothing here runs when a public method is called.
"""

_ENTRY = None
_CONTEXT = None

# Only these schemas use forest_estimator's constructor metadata and the
# trees_public_lifecycle_native envelope. Other registered tree owners retain
# their own native constructor/public-operation connections.
_PUBLIC_FOREST_KINDS = ("rf_classifier", "rf_regressor", "et_classifier", "et_regressor",
                        "dt_classifier", "dt_regressor")

#: The tree bindings the owner launches, by numeric mode, for every tree
#: class: the tree family's images and the score image every tree `score`
#: reads (bindings/trees_public_score_door.mojo:215,
#: trees_public_mixin_score_unpack.mojo:37; the metrics image until lane
#: metrics-split-1, 2026-11-28, which carried the same four entries).
#: Lane post090-vsplit-B (2026-12-01): the cluster family's x_neighbors image is
#: no longer connected here. It was added beside the meta-estimators (018b4862ff)
#: but no compiled tree code reads it from these tables: the tree owner reads
#: `trees_bindings` only through `trees_table` (bindings/trees_public_inputs_door.mojo)
#: with the names rf, trees, x_trees, score, gbdt, iforest and estimators, and
#: bindings/trees_route_boundary_door.mojo reads x_trees by name; a member or an
#: explainer that runs on the x_neighbors image resolves it through
#: `estimator_binding` (bindings/member_xneighbors_boundary_door.mojo,
#: bindings/trees_agnostic_native_door.mojo `_lp_open`), which loads it from the
#: member's own family connection. So every tree import stopped loading that image
#: in both numeric modes (and its host image at the device="cpu" load), and a
#: tree lane's process loads no cluster binding through this module.
_TREE_BINDINGS = ("_mojolearn_rf", "_mojolearn_trees", "_mojolearn_x_trees", "_mojolearn_score",
                  "_mojolearn_gbdt")
#: The bindings of one kind of tree class only, connected into the same tables
#: when the first class of that kind registers (lane py-tables-1, 2026-11-28;
#: before, every tree class's import loaded them): IsolationForest's entry
#: (core/iforest_entry.mojo) is the iforest image's (bindings/trees_public_iforest_door.mojo; lane binding-split-1);
#: the meta-estimators' one-program ridge reads the estimators image
#: (bindings/trees_public_meta_door.mojo `_ridge_multi_entry`, `multioutput_ridge_ref`).
#: In connection order; `_TREE_BINDINGS` + these are the connected set.
_KIND_BINDINGS = []
#: The private copies `derive` made: their state tuples follow a later connection.
_DERIVED = []
#: The base binding's input and label helpers (`_buffer._native`), always the
#: identical binary (they are byte moves and comparisons with no tier).
_BASE_HELPERS = ("cast_f64_to_f32", "all_finite_f32",
                 "all_finite_f64", "prepare_targets", "bincount_i64", "class_ratio_f64",
                 "gather_rows_bytes", "argmax_rows_f32", "argmax_rows_f64", "gather_i64", "gather_f64",
                 "unique_inverse", "reduce_stat", "cast_elements",
                 "check_indices_i64", "equal_elements")
# "gather_i32" left this list 2026-12-05 (audit lane ATB second run): its two tree readers call the base helper
# table's BH_GATHER_I32 typed (bindings/trees_public_boost_door.mojo, trees_public_gbdt_fit_door.mojo).


def _unavailable(error):
    # glue: an install without the compiled owner keeps the package
    # importable; the tree methods then explain what is missing.
    message = f"mojolearn: the tree ensembles need the compiled host binding: {error}"

    def unavailable(*args):
        raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    return unavailable


# One refusal spelling for the import-time bridges (lane py-dedupe, 2026-11-15).
from ._native_labels_bridge import _refusal  # noqa: E402


def _entries(module):
    # glue: retain the binding's compiled entry points once at connection
    from types import BuiltinFunctionType, ModuleType
    from . import _backend
    module = _backend.exact_host_module(module)  # import-time: the CPU-only facade resolved to its compiled host module once
    if type(module) is not ModuleType:
        # A missing tier or a refusing stub: touching it states the reason.
        try:
            getattr(module, "trees_owner_probe")
        except Exception as error:  # noqa: BLE001 - recorded, raised at the first call
            return _refusal(error)
        return "ImportError: this binding is not a compiled extension module"
    table = {}
    for name in dir(module):  # glue: the binding's exported names, once at import
        entry = getattr(module, name, None)
        if isinstance(entry, BuiltinFunctionType):
            table[name] = entry
    # glue: once at import, the score image's R^2 table key (a tuple it publishes: (mode, vendor), or
    # (mode, -1, entry address) from a build with no vendor word), which the tree doors' R^2 and accuracy
    # reach with one typed call (bindings/trees_public_score_door.mojo `trees_r2`,
    # trees_public_mixin_score_unpack.mojo `gbdt_adapter_score`; lane SCR, wave 6: were by-name entries)
    key = getattr(module, "metrics_r2_key", None)
    if type(key) is tuple:
        table["metrics_r2_key"] = key
    return table


#: The trees entry table's vendor words (core/trees_entry_table.mojo), the
#: mapping xtrees/glue_runs.mojo::x_trees_glue_vendor applies at publication.
_NATIVE_VENDORS = {"cpu": 0, "metal": 1, "cuda": 2, "hip": 3}


#: The images whose native callers read a (tier, vendor) key, with the two
#: probes each exports: x_trees (lane calltable-trees; its glue and DART
#: tables), gbdt (lane calltable-gbdt-forest-dart; core/gbdt_entry_table.mojo)
#: and the two forest images (lane calltable-forest; core/forest_entry_table.mojo).
_NATIVE_KEYED = {
    "_mojolearn_x_trees": ("x_trees_numeric_mode", "x_trees_vendor", "x_trees_native_key"),
    "_mojolearn_gbdt": ("gbdt_numeric_mode", "gbdt_vendor", "gbdt_native_key"),
    "_mojolearn_rf": ("rf_numeric_mode", "rf_vendor", "rf_native_key"),
    "_mojolearn_trees": ("trees_numeric_mode", "trees_vendor", "trees_native_key"),
    # IsolationForest's native entry (core/iforest_entry.mojo), published by
    # the iforest image of the tier (`_mojolearn_iforest_host` on the CPU
    # column; the svm image until lane binding-split-1, 2026-11-28).
    "_mojolearn_iforest": ("iforest_numeric_mode", "iforest_vendor", "iforest_native_key"),
}


def _native_key(table, name):
    # glue: once at import, the connected image's (tier, vendor) key, which
    # its native callers read instead of looking entries up by name. An image
    # without one leaves the key absent and its native callers refuse.
    mode_probe, vendor_probe, slot = _NATIVE_KEYED[name]
    try:
        mode = int(table[mode_probe]())  # import-time: the image's compiled tier
        vendor = _NATIVE_VENDORS.get(str(table[vendor_probe]()), -1)  # import-time: the image's vendor
    except Exception:  # noqa: BLE001 - absent probes leave the key absent
        return
    if vendor >= 0 and mode in (0, 1):
        table[slot] = (mode, vendor)
    elif name == "_mojolearn_rf" and "rf_tree_member_unkeyed" in table and mode in (0, 1):
        # glue: once at import, a build with no vendor word: its Tree member entry's address (the image keeps it
        # for its lifetime), which DecisionTree's get_depth / get_n_leaves call (bindings/trees_public_auxiliary_door.mojo).
        address = int(table["rf_tree_member_unkeyed"]())  # import-time: the image's unkeyed Tree member entry
        if address:
            table["rf_tree_member_unkeyed_key"] = (mode, address)
    elif name == "_mojolearn_x_trees" and "x_trees_glue_unkeyed" in table and mode in (0, 1):
        # glue: once at import, a build with no vendor word: its x_trees glue entry's address (the image keeps it
        # for its lifetime), which TreeExplainer calls (bindings/trees_explainer_native_door.mojo `trees_glue_key`).
        address = int(table["x_trees_glue_unkeyed"]())  # import-time: the image's unkeyed glue entry
        if address:
            table["x_trees_glue_unkeyed_key"] = (mode, address)


def _estimators_native_key(table):
    # glue: once at import, the connected estimators image's (tier, vendor)
    # key, which MultiOutputRegressor's one-program ridge reads to reach the
    # ridge multi table (core/linear_entry_table_multi.mojo; lane
    # calltable-base-helpers). An image without one leaves the key absent and
    # the native caller fits one member per column, as before.
    try:
        mode = int(table["estimators_numeric_mode"]())  # import-time: the image's compiled tier
        vendor = _NATIVE_VENDORS.get(str(table["estimators_vendor"]()), -1)  # import-time: the image's vendor
    except Exception:  # noqa: BLE001 - absent probes leave the key absent
        return
    if vendor >= 0 and mode in (0, 1):
        table["estimators_native_key"] = (mode, vendor)


_X_TREES = None


def x_trees_tables():
    """{mode: the x_trees binding's entry table, or the refusal recorded for
    it}, both numeric modes, connected once per process. Model selection
    connects it at its own import (a search's and RFE's META entry runs on
    the x_trees image, bindings/member_ensemble_boundary_door.mojo
    `_msel_x_trees`) without loading the tree family; the tree owner's
    `_bindings` reuses the same tables (lane w3f3-a: the door imported
    `_expansion_trees` through an importlib connection that never existed)."""
    global _X_TREES
    if _X_TREES is None:
        from . import _backend
        selected = _backend.default_mode()
        name = "_mojolearn_x_trees"
        tables = {}
        for mode in (selected, "fast" if selected == "identical" else "identical"):  # glue: the two numeric modes
            try:
                table = _entries(_backend.binding(name, mode))
            except Exception as error:  # noqa: BLE001 - recorded, raised at the first call
                table = _refusal(error)
            if isinstance(table, dict):
                _native_key(table, name)
            tables[mode] = table
        _X_TREES = tables
    return _X_TREES


def _bindings():
    # glue: connect each tree binding of both numeric modes once at import
    from . import _backend
    selected = _backend.default_mode()
    connected = {}
    for mode in (selected, "fast" if selected == "identical" else "identical"):  # glue: the two numeric modes
        per_mode = {}
        for name in _TREE_BINDINGS:  # glue: the fixed tree binding names
            per_mode[name] = _table(name, mode)
        connected[mode] = per_mode
    return connected


def _table(name, mode):
    # glue: one tree binding's entry table in one numeric mode, once
    from . import _backend
    if name == "_mojolearn_x_trees":
        return x_trees_tables()[mode]  # connected once, shared with model selection
    try:
        table = _entries(_backend.binding(name, mode))
    except Exception as error:  # noqa: BLE001 - recorded, raised at the first call
        table = _refusal(error)
    if name == "_mojolearn_estimators" and isinstance(table, dict):
        _estimators_native_key(table)
    if name in _NATIVE_KEYED and isinstance(table, dict):
        _native_key(table, name)
    return table


_RELEASE_NAMES = ('forest_release_gpu', 'gbdt_resident_release', 'iforest_resident_release')  # glue: existing compiled release ABIs


def _connect_kind(context, names):
    # glue: once per binding, at the registration of the first class that
    # needs it: its tables join `trees_bindings` (both modes, in place, so
    # every derived copy reads them), the retained tables and the resident
    # releases (on the context and on every derived copy), and, when the CPU
    # table set is already loaded, its host image joins that set too.
    names = tuple(name for name in names if name not in _KIND_BINDINGS and name not in _TREE_BINDINGS)  # glue: the kind's fixed binding names
    if not names:
        return
    _KIND_BINDINGS.extend(names)
    tables = []
    for mode, per_mode in context['trees_bindings'].items():  # glue: the two numeric modes
        for name in names:  # glue: the kind's fixed binding names
            per_mode[name] = _table(name, mode)
            if type(per_mode[name]) is dict:
                tables.append(per_mode[name])
    cpu = context.get('trees_cpu_bindings')
    if cpu is not None:
        added = _cpu_tables(names)
        cpu['identical'].update(added)
        cpu['fast'].update({name: _CPU_FAST_REFUSAL for name in names})  # glue: the kind's fixed binding names
        tables.extend(table for table in added.values() if type(table) is dict)
    tables = tuple(tables)
    context['trees_state_retained'] = context['trees_state_retained'] + tables
    context['trees_state_releases'] = context['trees_state_releases'] + tuple(
        table[name] for table in tables for name in _RELEASE_NAMES if name in table)  # glue: the added images' resident release identities
    for copy in _DERIVED:  # glue: the private copies taken before this connection
        for key in ('trees_state_retained', 'trees_state_releases'):
            copy[key] = context[key]


def _helpers():
    # glue: the base binding's helpers, resolved once at import
    from ._buffer import _native
    table = {}
    for name in _BASE_HELPERS:  # glue: the fixed helper names
        try:
            table[name] = _native(name)
        except Exception as error:  # noqa: BLE001 - recorded, raised at the first call
            table[name] = _refusal(error)
    # glue: once at import, the base helper table key the native doors read
    # (lane calltable-base-helpers); a binary without one records the refusal
    from ._buffer import base_native_key
    try:
        table["base_native_key"] = base_native_key()
    except Exception as error:  # noqa: BLE001 - recorded, raised at the first call
        table["base_native_key"] = _refusal(error)
    return table


def connect():
    """`(entry, context)`: the compiled tree owner and the context every
    connected class shares. Connected once; later calls return the same
    pair."""
    global _ENTRY, _CONTEXT
    if _CONTEXT is not None:
        return _ENTRY, _CONTEXT
    from types import BuiltinFunctionType
    try:
        from ._native_host_owner import _binding
        from ._native_classical_bridge import _state_context, connect_doors
        module = _binding()._module
        entry = module.classical_native_call
        if not isinstance(entry, BuiltinFunctionType):
            raise TypeError("the tree ensembles require the compiled classical_native_call entry")
        context = _state_context()
        # The tree and composition doors (lane family-door-1, 2026-11-28): the
        # operations passed with this context (core/native_operation_codes.mojo
        # `classical_glue_doors`, "trees").
        connect_doors("trees")
    except ImportError as error:
        _ENTRY, _CONTEXT = _unavailable(error), {"trees_unavailable": str(error)}
        return _ENTRY, _CONTEXT
    from ._native_loaded_modules import REAL_TYPES, INTEGRAL_TYPES
    import types
    from ._labels import ClassLabels
    from ._native_labels_bridge import label_context
    # glue: public regressor outputs use the shared native label cast helpers.
    context.update(label_context())
    from . import _backend
    _backend.default_mode()  # glue: settle the process default the native mode falls back to
    context.update(
        trees_bindings=_bindings(), trees_helpers=_helpers(), trees_classes={}, trees_defaults={},
        trees_boost_classes={}, trees_meta_classes={},
        trees_constructors={}, trees_gbdt_adapter_constructors={}, trees_state_layouts={},
        trees_missing=object(), trees_namespace=types.SimpleNamespace,
        trees_real_type=REAL_TYPES, trees_integral_type=INTEGRAL_TYPES,
        classifier_labels_class=ClassLabels,
        classifier_labels_namespace=dict(vars(ClassLabels)),
        classifier_labels_mro=type.__dict__["__mro__"].__get__(ClassLabels),
    )
    from ._native_owner_lifetime import connect_owner_context
    connect_owner_context(context)
    tables = tuple(table for modes in context['trees_bindings'].values()  # glue: fixed native binding tables retained independently of model lifetime
                   for table in modes.values() if type(table) is dict)  # glue: exclude import-time refusal strings
    context['trees_state_retained'] = tables
    context['trees_state_releases'] = tuple(table[name] for table in tables  # glue: native forest/GBDT/IsolationForest resident release identities, once at connection
                                           for name in ('forest_release_gpu', 'gbdt_resident_release', 'iforest_resident_release')  # glue: existing compiled release ABIs
                                           if name in table)
    connect_cpu_device(context)
    # glue: the one device="cpu" table (class -> True or the sentence why not), read by the
    # meta-estimators' member device check (bindings/trees_meta_device_door.mojo), as the
    # constructor's device check reads it; the same dictionary, filled as classes register.
    from ._device_table import CPU_CLASSES
    context["device_cpu"] = CPU_CLASSES
    _ENTRY, _CONTEXT = entry, context
    return _ENTRY, _CONTEXT


#: `device="cpu"` in a numeric mode the CPU has no build of.
_CPU_FAST_REFUSAL = ("ValueError: device='cpu' runs in identical mode only; "
                     "numeric_mode='fast' runs on a GPU whose wheel carries fast kernels")


def connect_cpu_device(context):
    """Register the CPU table set of `device="cpu"` beside the device table
    set: it loads at the first device="cpu" admission beside a GPU set
    (fx-host-import, `_native_family_bridge.cpu_load_later`), never at
    import; an estimator restored without construction connects it at its
    first CPU route (bindings/trees_route_boundary_door.mojo
    `trees_cpu_context`). Nothing is registered in a CPU-only process."""
    # glue: import-time registration, once
    if context.get("vendor") == "cpu":
        return
    from ._native_family_bridge import cpu_load_later
    cpu_load_later(context, lambda: _load_cpu_device(context))


def _load_cpu_device(context):
    """Connect the CPU table set of `device="cpu"` once, beside the device
    table set (`context["trees_bindings"]`).

    On a GPU installation the host image of every tree binding is loaded and
    its entries kept under `context["trees_cpu_bindings"]`, in the shape of
    `trees_bindings`: exactly the tables a CPU-only installation connects.
    The compiled owner runs a `device="cpu"` estimator's operations on this
    set (bindings/trees_route_boundary_door.mojo). In a CPU-only process the
    selected set already is the CPU set and nothing is loaded. A host image
    that is not built is kept as its refusal text, said by the first
    operation that needs one of its entries."""
    # glue: load the CPU images once and retain their entry tables
    if "trees_cpu_bindings" in context:
        return
    names = _TREE_BINDINGS + tuple(_KIND_BINDINGS)  # the connected set (lane py-tables-1)
    per_mode = _cpu_tables(names)
    context["trees_cpu_bindings"] = {
        "identical": per_mode,
        "fast": {name: _CPU_FAST_REFUSAL for name in names},  # glue: the fixed tree binding names
    }
    # The CPU images' entry tables and resident releases join the device
    # set's: fitted state of either set is admitted and released by identity.
    tables = tuple(table for table in per_mode.values() if type(table) is dict)  # glue: exclude import-time refusal strings
    context['trees_state_retained'] = context['trees_state_retained'] + tables
    context['trees_state_releases'] = context['trees_state_releases'] + tuple(
        table[name] for table in tables  # glue: the CPU images' resident release identities, once at the CPU load
        for name in ('forest_release_gpu', 'gbdt_resident_release', 'iforest_resident_release')  # glue: existing compiled release ABIs
        if name in table)
    # The label steps of a device="cpu" classifier run the host label kernels
    # (bindings/labels_descriptor_boundary_door.mojo `labels_scope`): its CPU
    # label scope, built once here, last.
    from ._native_labels_bridge import cpu_scope
    cpu_scope(context)


def _cpu_tables(names):
    # glue: the host image entry tables of `names`, once each, at the CPU load
    # (the loop `_load_cpu_device` ran inline before lane py-tables-1)
    from . import _backend, _host_routes
    routed = _host_routes.routed_modules()
    per_mode = {}
    for name in names:  # glue: the fixed tree binding names
        try:
            basename = routed.get(name)
            if basename is None:
                raise ImportError(f"mojolearn: {name} has no CPU build, so device='cpu' cannot run it")
            per_mode[name] = _entries(_backend.load_host_module(basename))
        except Exception as error:  # noqa: BLE001 - recorded, raised at the first call
            per_mode[name] = _refusal(error)
        if name == "_mojolearn_estimators" and isinstance(per_mode[name], dict):
            _estimators_native_key(per_mode[name])
        if name in _NATIVE_KEYED and isinstance(per_mode[name], dict):
            _native_key(per_mode[name], name)
    return per_mode


#: The keys `_load_cpu_device` adds to or replaces in the connection context
#: (the CPU table set, the retained tables and releases that include the CPU
#: images', and the CPU label scope `cpu_scope` builds).
_CPU_KEYS = ("trees_cpu_bindings", "trees_state_retained", "trees_state_releases",
             "labels_cpu_entries", "labels_cpu_scope")


def derive(context):
    """A private copy of the connection context (a family's fixed CV owner,
    `_native_msel_more.owner_for`) that follows the CPU table set's load: the
    copy is taken at the family's import, the CPU table set loads at the
    first device="cpu" admission, after it (`cpu_load_later`, which runs the
    connection context's own load first, in registration order)."""
    # glue: once per derived owner, at its family's import
    copy = dict(context)
    _DERIVED.append(copy)  # its state tuples follow `_connect_kind` (lane py-tables-1)
    if "trees_unavailable" in context or context.get("vendor") == "cpu":
        return copy
    from ._native_family_bridge import cpu_load_later
    cpu_load_later(copy, lambda: _follow_cpu(context, copy))
    return copy


def _follow_cpu(context, copy):
    # glue: once, at the CPU load: the copy takes the CPU keys of its source
    for key in _CPU_KEYS:  # glue: the fixed CPU connection keys
        if key in context:
            copy[key] = context[key]


#: The tree bindings a saved tree model's predict admits its member through: HostForest's the RandomForest /
#: ExtraTrees images, HostGBDT's the gradient-boosting image (bindings/forest_member_common_boundary_door.mojo
#: `forest_member_host_admit`, bindings/member_gbdt_boundary_door.mojo `_host_admit`).
_HOST_TREE_BINDINGS = ("_mojolearn_rf", "_mojolearn_trees", "_mojolearn_gbdt")
_HOST_TREE_RUN = None


def host_tree_run_context():
    """The run context of the saved tree models' predicts (HostForest, HostGBDT), built once per process, at
    the first hold miss of such a predict (bindings/member_forest_host_public_door.mojo
    `host_tree_trees_context`, which keeps the answer; the forest host module's import enters only this loader):
    on a CPU-only process the connection context itself (its table set is the CPU set); on a GPU process a
    private copy whose table set is the host modules of `_HOST_TREE_BINDINGS` only and whose vendor is 'cpu'
    (what the member admissions test, `_process_cpu_only`: the selected set IS the CPU set). Lane TFIX2-TREES:
    the admissions reached the CPU set through `trees_cpu_context`, whose first use loaded every tree binding's
    host module (and the label scope); it then built this context at the import, which made every import of
    `_forest_host` on a GPU process load three host modules (audit lane AUDIT-T2TREES: now at the first use)."""
    # glue: once per process, at the first saved tree model's hold miss; never at import, never per call
    global _HOST_TREE_RUN
    if _HOST_TREE_RUN is not None:
        return _HOST_TREE_RUN
    _, context = connect()
    if "trees_unavailable" in context or context.get("vendor") == "cpu":
        run = context
    else:
        run = dict(context)
        run["trees_bindings"] = {
            "identical": _cpu_tables(_HOST_TREE_BINDINGS),
            "fast": {name: _CPU_FAST_REFUSAL for name in _HOST_TREE_BINDINGS},  # glue: the fixed binding names
        }
        run["vendor"] = "cpu"
    _HOST_TREE_RUN = run
    return run


def device_vendor_used(self):
    """The vendor of the compiled binaries this estimator's operations run
    on: ``'cpu'`` for ``device='cpu'``, otherwise this installation's GPU
    vendor (``'cuda'``, ``'hip'`` or ``'metal'``; ``'cpu'`` on a CPU-only
    installation)."""
    entry, context = connect()
    return entry(self, "trees_device_vendor_used", (), context)


def gbdt_adapter_numeric_mode_used(self):
    """The numeric mode this estimator runs in: ``'identical'`` or
    ``'fast'``, the tier of the compiled gradient-boosting binary its
    operations run on, not the argument it was given."""
    entry, context = connect()
    return entry(self, "trees_gbdt_adapter_numeric_mode_used", (), context)


def bindings(name=None):
    """The connected tree binding tables by numeric mode (for the archive
    owner's loaders), or None without the compiled owner. With `name`, the
    entries of that one binding by numeric mode (what a loader reads as
    `tables[mode][entry]`)."""
    connected = connect()[1].get("trees_bindings")
    if connected is None or name is None:
        return connected
    return {mode: per_mode.get(name) for mode, per_mode in connected.items()}  # glue: the two numeric modes


def connect_cpu_prediction():
    # glue: connect CPU CTR prediction metadata once, after package classes
    # exist. The native tree owner also serves plain GradientBoosting, whose
    # CPU categorical predict needs the same registry as explicit HostGBDT.
    # Waiting for a saved-model API import left that native route unconnected.
    # GPU installs connect it through their existing explicit host API import.
    if _CONTEXT is None or _CONTEXT.get("vendor") != "cpu":
        return
    from . import _forest_host  # noqa: F401 - registers the native host tree/archive context


def register(cls, kind, **tables):
    """Connect one public tree class at its definition: `kind` names the
    native owner's schema for it ("rf_classifier", "et_regressor", ...);
    `tables` are its fixed lookup tables (criteria, refusal texts)."""
    _, context = connect()
    if "trees_unavailable" in context:
        return
    public_forest = kind in _PUBLIC_FOREST_KINDS
    if public_forest and cls not in context["trees_constructors"]:
        raise TypeError("native public forests require constructor metadata before registration")
    import inspect
    context["trees_classes"][cls] = kind
    # The constructor defaults, for an estimator the owner assembles itself
    # (a splitter='random' tree's inner forest).
    signature = inspect.signature(cls.__init__)
    context["trees_defaults"][cls] = {
        name: p.default for name, p in signature.parameters.items()  # glue: the constructor's parameters, once at definition
        if name != "self" and p.default is not inspect.Parameter.empty}
    for key, value in tables.items():  # glue: the class's fixed lookup tables, once at definition
        context.setdefault(key, value)
    if public_forest:
        _connect_public_forest(cls, context)
    elif kind == 'gbdt':
        from ._native_classical_bridge import _layout
        context['trees_state_layouts'][cls] = {
            'classical_public_layouts': {cls: _layout(cls, None)}, 'classical_public_installed': True}
    elif kind == "iforest":
        _connect_kind(context, ("_mojolearn_iforest",))
        _connect_public_iforest(cls)


def _connect_public_iforest(cls):
    # glue: iforest_public_lifecycle owns the complete public operation
    # natively, and the native archive loader publishes the fitted state. A
    # package class gets no Python validation/output/loader wrappers at its
    # definition (`_mode`, lane py-mode-wrappers 2026-11-15), so the former
    # unwrap loop here is deleted; only the marker remains.
    cls._mojolearn_native_public = True


def connect_gbdt_parameters(base, classes, metadata):
    # glue: install the native public constructor only after both adapter classes
    # exist, before shared parameter/attribute plans capture their final methods.
    import functools
    import inspect
    from ._native_classical_bridge import _layout
    entry, context = connect()
    original = base.__init__
    signature = inspect.signature(original)

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        return entry(self, 'trees_gbdt_adapter_construct', (base, args, kwargs), context)

    initialize.__signature__ = signature
    base.__init__ = initialize

    if 'trees_unavailable' in context:
        return
    rows = tuple((p.name, int(p.kind), p.default is inspect.Parameter.empty,
                  None if p.default is inspect.Parameter.empty else p.default)
                 for p in signature.parameters.values() if p.name != 'self')  # glue: fixed constructor signature
    if any(row[1] not in (0, 1, 3) for row in rows):  # glue: native binder's supported named-argument kinds
        raise TypeError('native GBDT constructors require named parameters')
    for cls in (base,) + tuple(classes):  # glue: built-in adapter storage plans
        layout = _layout(cls, None)
        namespaces = tuple(type.__dict__['__dict__'].__get__(parent)  # glue: raw native class namespaces
                           for parent in type.__dict__['__mro__'].__get__(cls))  # glue: fixed class ancestry
        # Native attribute slots install later; constructor writes never invoke
        # __getattribute__. Setter/dictionary/finalizer protocols stay pinned.
        hooks = tuple((name, next((row[name] for row in namespaces if name in row), None))  # glue: fixed inherited write/lifetime hooks
                      for name in ('__setattr__', '__getattr__', '__del__'))  # glue: no user setter/finalizer callbacks
        context['trees_gbdt_adapter_constructors'][cls] = (rows, layout['fields_get'], hooks)
        context['trees_state_layouts'][cls] = {
            'classical_public_layouts': {cls: layout}, 'classical_public_installed': True}
    context['trees_gbdt_parameter_metadata'] = metadata
    # glue: each adapter's public owner performs validation, tracking and
    # output conversion; the package installs no Python decorators on these
    # classes (`_mode`), so nothing is unwrapped here.
    from types import BuiltinFunctionType, MethodType
    from ._native_host_owner import _binding
    module = _binding()._module
    attribute, factory = module.standard_scaler_attribute_call, module.classical_attribute_descriptor
    if type(attribute) is not BuiltinFunctionType or type(factory) is not BuiltinFunctionType:
        raise TypeError('native GBDT adapters require compiled attribute entries')
    descriptor = factory(MethodType(attribute, context))
    for cls in (base,) + tuple(classes):  # glue: fixed adapter public classes
        cls.__getattribute__ = descriptor
        cls._mojolearn_native_public = True
        layout = _layout(cls, descriptor)
        # `feature_importances_` (lane w3-fix-a, row 1): the adapters' property object is bound to its native
        # read, resolved here once: (the property, the compiled tree entry, (operation, arguments, context)).
        # The attribute door calls that entry, never the property's Python getter (before, it refused the
        # property as an unconnected Python descriptor).
        importances = next((row['feature_importances_'] for row in (type.__dict__['__dict__'].__get__(parent)  # glue: raw native class namespaces
                            for parent in type.__dict__['__mro__'].__get__(cls)) if 'feature_importances_' in row), None)  # glue: fixed class ancestry
        if importances is not None:
            layout['bindings']['feature_importances_'] = (importances, entry, ('trees_gbdt_feature_importances', (), context))
        context.setdefault('classical_public_layouts', {})[cls] = layout
        context['trees_state_layouts'][cls] = {
            'classical_public_layouts': {cls: layout}, 'classical_public_installed': True}
    context['classical_public_installed'] = True
    context['classical_attribute_descriptor'] = descriptor
    context['trees_gbdt_adapter_public_classes'] = {cls: cls._estimator_type for cls in classes}  # glue: fixed native classifier/regressor identity


def _connect_public_forest(cls, context):
    # Connect the existing native fit/predict owner to the exact built-in
    # classes. Validation, fit tracking and output conversion live in
    # trees_public_lifecycle_native; the package installs no Python
    # decorators on these classes (`_mode`), so nothing is unwrapped here.
    rows, getter, previous = context['trees_constructors'][cls]
    from types import BuiltinFunctionType, MethodType
    from ._native_host_owner import _binding
    from ._native_classical_bridge import _layout
    module = _binding()._module
    attribute = module.standard_scaler_attribute_call
    factory = module.classical_attribute_descriptor
    if type(attribute) is not BuiltinFunctionType or type(factory) is not BuiltinFunctionType:
        raise TypeError('native forests require compiled attribute entries')
    descriptor = factory(MethodType(attribute, context))
    cls.__getattribute__ = descriptor
    cls._mojolearn_native_public = True
    context.setdefault('classical_public_layouts', {})[cls] = _layout(cls, descriptor)
    context['classical_public_installed'] = True
    context['classical_attribute_descriptor'] = descriptor
    # Constructor metadata was captured before the native attribute slot was
    # installed. Retain its final hook identities without runtime inspection.
    ancestry = type.__dict__['__mro__'].__get__(cls)
    namespaces = tuple(type.__dict__['__dict__'].__get__(base) for base in ancestry)  # glue: final connected storage layout
    hooks = tuple((name, next((row[name] for row in namespaces if name in row), None))  # glue: import-time inherited hook lookup
                  for name, _ in previous)  # glue: fixed final constructor hook identities
    context['trees_constructors'][cls] = (rows, getter, hooks)


def register_boost(cls, kind, **tables):
    """Connect one bagged or boosted tree ensemble class at its definition:
    `kind` names its schema in bindings/trees_public_boost_door.mojo
    ("bagging_classifier", "ada_regressor", "dart_classifier", "rte", ...);
    `tables` are its fixed lookup tables and the member classes it builds."""
    _, context = connect()
    if "trees_unavailable" in context:
        return
    context["trees_boost_classes"][cls] = kind
    for key, value in tables.items():  # glue: the class's fixed lookup tables, once at definition
        context.setdefault(key, value)
    if kind.startswith("dart_"):
        # The DART entry and the DART member entry (bindings/_mojolearn_dart.mojo;
        # the x_trees image's until lane binding-split-e-1, 2026-11-28): loaded,
        # so published, when the first DART class registers, before any of its
        # operations; the door resolves them by (tier, vendor), never by name.
        _connect_kind(context, ("_mojolearn_dart",))


def register_meta(cls, kind):
    """Connect one meta-estimator class at its definition: `kind` names its
    schema in bindings/trees_public_meta_door.mojo ("voting_classifier",
    "stacking_regressor", "multioutput_classifier", "ovr", "calibrated", ...)."""
    _, context = connect()
    if "trees_unavailable" in context:
        return
    context["trees_meta_classes"][cls] = kind
    if kind == "multioutput_regressor":
        # The linear family's estimators image has one reader in the tree
        # owner: MultiOutputRegressor's one-program ridge
        # (bindings/trees_public_meta_door.mojo `_ridge_multi_entry`,
        # `multioutput_ridge_ref`, `_ridge_store_predict`; its SHAP plan,
        # bindings/trees_agnostic_native_door.mojo `_multi_plan`), each on a
        # MultiOutputRegressor's own fit or `_multi_ridge`. Lane
        # post090-vsplit-B (2026-12-01): connected when that class registers,
        # once, at its import, as before; the other meta-estimators (voting,
        # stacking, one-vs-rest, calibration, MultiOutputClassifier) no
        # longer load a linear binary at their import.
        _connect_kind(context, ("_mojolearn_estimators",))
    # These classes already completed their constructor/numeric-mode setup;
    # trees_public_meta_lifecycle owns their runtime semantics. The package
    # installs no Python decorators on them (`_mode`, lane py-mode-wrappers
    # 2026-11-15), so nothing is unwrapped: each public door is bound as the
    # class's own plain function. getattr on the class returns an
    # `available_if`'s function, so VotingClassifier.predict_proba becomes
    # plain too (as before): its availability is the native door's call-time
    # refusal under voting='hard', with no Python __get__ per access.
    import inspect
    for name in ('fit', 'fit_transform', 'predict', 'predict_proba', 'transform', 'score'):  # glue: fixed public meta-estimator doors
        method = getattr(cls, name, None)
        if inspect.isfunction(method):
            setattr(cls, name, method)
    cls._mojolearn_native_public = True
