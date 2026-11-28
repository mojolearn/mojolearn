# SPDX-License-Identifier: Apache-2.0
"""The family-neutral base of the CPU saved-model classes (lane
host-glue-split-1, 2026-11-28).

`python/mojolearn/_classical_host.py` declared the host class of every family
in one module, so it imported every family's public module at its top and
every importer loaded every family's glue and the binaries that glue connects
(the neural optimizer included, through `HostEmbedding`). The classes now live
one module per family (`_host_linear.py`, `_host_solver.py`, `_host_decomp.py`,
`_host_cluster.py`, `_host_kernel.py`, `_host_trees.py`, `_host_neighbors.py`,
`_host_series.py`, `_host_manifold.py`, `_host_prep.py`, `_host_linalg.py`,
`_host_neural.py`; the tree twins stay in `_forest_host.py` and
`_gbdt_host.py`). This module holds what they share and imports none of them:

- `_HostBound`, `_NativeArchiveLoad` and the three method markers;
- the saved-model contexts of the compiled owner, built once here
  (`_native_host_archive_bridge.connect`, the explicit CPU inference context,
  `_native_host_archive_predict.connect`) with no class in them;
- the registration calls a family's module makes once, at ITS import, for its
  own classes (`register_basenames`, `host_entries`, `register_formats`,
  `register_inference`, `register_predictions`, `publish_archive`, `publish`);
- `_FORMAT_MODULES`, saved-format tag -> the module that registers it, and
  the public loaders `host_model`, `host_predict` and `host_predict_proba`.

The format tag of a file is read by the compiled reader, not here. A file of a
loaded family takes the one native call and the one read it always took. A
file of a family whose module is not imported makes the reader return that
family's waiting record (`_FormatFamily`, held in `_PENDING_FORMATS`) in place
of a model; the loader recognises the record by its type, imports the one
module it names and calls the reader once more. That second read happens once
per family per process, and nothing is decided from an error's text (lane
host-glue-finish-1; the loaders matched the reader's "no supported schema"
message before). A tag nothing registers and a damaged file raise what they
always raised.

The shared classical owner and context are where every saved-model operation
is connected. They are imported from the family-neutral `_classical_owner`
(lane host-glue-finish-1: they were made by `linear_model`, which was
therefore loaded with any host family); `linear_model._native_classical` and
`linear_model._CLASSICAL` are the same objects once that module is imported.

This module holds no arithmetic.
"""
import importlib

from . import _backend, _digest_fields, _native_classical_bridge
from . import _native_host_archive_bridge, _native_host_archive_predict
from . import _classical_owner
from ._classical_owner import _CLASSICAL, _native_classical

# The doors of the operations the host models and the saved-model inference
# pass (`host_infer_*`, `host_tree_*`: tree door; `host_archive_*`: composition
# door), connected at this module's import, which every host module imports
# (lane family-door-1, 2026-11-28: bindings/native_operation_codes.mojo
# `classical_glue_doors`, "host"). An install without the compiled owner
# connects nothing: its entry already raises what is missing.
if "classical_unavailable" not in _CLASSICAL:
    _native_classical_bridge.connect_doors("host")

#: The module path the host classes are known by: `cls.__module__`, the name
#: pickles and reprs carry, the module the class connections scan
#: (`_native_full_reset_params`, `_native_mode_reconstruction`,
#: `_native_public_attributes`, `_native_mode_metadata`). Every family module
#: publishes its classes into that module's namespace (`publish`). No compiled
#: door reads that module any more (lane host-glue-finish-1: the series door
#: reads `mojolearn._host_series`, the gradient-boosting door imports
#: `mojolearn._forest_host`).
_FACADE = __package__ + "._classical_host"

#: GPU family -> the host binding a host subclass of that family binds. Each
#: family's module enters its own rows (`register_basenames`); the expansion
#: doors' rows are merged by `_classical_host._merge_expansion_doors`.
_HOST_BASENAMES = {}

#: format tag -> {estimator name: host class}, of the families imported so
#: far. A file whose `estimator` member names another class is refused by that
#: class's own `load`.
_FORMATS = {}

#: Every classical saved-format tag, in the order the one registry declared
#: them. Fixed text: the compiled owner's classical-only admission reads it
#: whether or not the family's module is imported, and each family's module
#: checks its own tags against it at import (`register_formats`).
CLASSICAL_FORMATS = (
    "mojolearn-arima-1", "mojolearn-arima-2", "mojolearn-holtwinters-1", "mojolearn-umap-1",
    "mojolearn-spectral-1", "mojolearn-scaler-1", "mojolearn-cd-1", "mojolearn-kernel-ridge-1",
    "mojolearn-nystroem-1", "mojolearn-rbf-sampler-1", "mojolearn-linear-2", "mojolearn-logistic-1",
    "mojolearn-tsvd-1", "mojolearn-pca-1", "mojolearn-kde-1", "mojolearn-svc-1", "mojolearn-iforest-1",
    "mojolearn-iforest-2", "mojolearn-gmm-1", "mojolearn-hdbscan-2", "mojolearn-gp-1", "mojolearn-svr-1",
    "mojolearn-dbscan-1", "mojolearn-agglomerative-1", "mojolearn-kmeans-1", "mojolearn-knn-1",
    "mojolearn-radius-1", "mojolearn-cholesky-1", "mojolearn-ivf-flat-1", "mojolearn-embedding-1",
    "mojolearn.gpc.v1",
)

#: saved-format tag -> the package module whose import registers the host
#: classes of that format. Module NAMES only: nothing here imports a family.
_FORMAT_MODULES = {
    "mojolearn-arima-1": "_host_series", "mojolearn-arima-2": "_host_series",
    "mojolearn-holtwinters-1": "_host_series",
    "mojolearn-umap-1": "_host_manifold",
    "mojolearn-spectral-1": "_host_cluster", "mojolearn-kde-1": "_host_cluster",
    "mojolearn-gmm-1": "_host_cluster", "mojolearn-hdbscan-2": "_host_cluster",
    "mojolearn-dbscan-1": "_host_cluster", "mojolearn-agglomerative-1": "_host_cluster",
    "mojolearn-kmeans-1": "_host_cluster",
    "mojolearn-scaler-1": "_host_prep",
    "mojolearn-cd-1": "_host_solver",
    "mojolearn-kernel-ridge-1": "_host_kernel", "mojolearn-nystroem-1": "_host_kernel",
    "mojolearn-rbf-sampler-1": "_host_kernel", "mojolearn-svc-1": "_host_kernel",
    "mojolearn-svr-1": "_host_kernel", "mojolearn-gp-1": "_host_kernel", "mojolearn.gpc.v1": "_host_kernel",
    "mojolearn-linear-2": "_host_linear", "mojolearn-logistic-1": "_host_linear",
    "mojolearn-tsvd-1": "_host_decomp", "mojolearn-pca-1": "_host_decomp",
    "mojolearn-iforest-1": "_host_trees", "mojolearn-iforest-2": "_host_trees",
    "mojolearn-knn-1": "_host_neighbors", "mojolearn-radius-1": "_host_neighbors",
    "mojolearn-ivf-flat-1": "_host_neighbors",
    "mojolearn-cholesky-1": "_host_linalg",
    "mojolearn-embedding-1": "_host_neural",
    # The tree twins (`_forest_host._FORMATS`, its groves suffix, `_gbdt_host.GBDT_FORMAT`):
    # `_forest_host` registers both classes (`_register_tree_twins`).
    "mojolearn-randomforest-1": "_forest_host", "mojolearn-extratrees-1": "_forest_host",
    "mojolearn-randomforest-1-parallel-groves-1": "_forest_host",
    "mojolearn-extratrees-1-parallel-groves-1": "_forest_host",
    "mojolearn-gbdt-1": "_forest_host",
}

#: Every family host module, in the order the one registry declared its first
#: class. `_classical_host.load_all` and `_families.load_all` import these.
FAMILY_MODULES = (
    "_host_linear", "_host_decomp", "_host_cluster", "_host_kernel", "_host_trees", "_host_linalg",
    "_host_neighbors", "_host_series", "_host_manifold", "_host_prep", "_host_solver", "_host_neural",
)


class _HostBound:
    """Bind the class's family and declared helpers to CPU modules only.

    Undeclared families are refused, so a host subclass cannot reach a GPU
    binding by accident.
    """

    __module__ = _FACADE

    _HOST_INFERENCE_ONLY = True
    _HOST_AUX_BINDINGS = ()

    def _bind(self, name=None):
        name = name or self._BINDING
        if ((name != self._BINDING and name not in self._HOST_AUX_BINDINGS)
                or name not in _HOST_BASENAMES):
            raise ImportError(
                f"mojolearn: the host {type(self).__name__} serves "
                f"{self._BINDING} only, not {name}"
            )
        mode = getattr(self, "numeric_mode", None)
        if mode is not None and mode != "identical":
            raise ValueError(
                f"mojolearn: {type(self).__name__} runs IDENTICAL only on the "
                f"host; this model was saved {mode!r}"
            )
        return _backend.load_host_module(_HOST_BASENAMES[name])

    def vendor_used(self):
        return "cpu"

    def model_sha256(self):
        """SHA-256 over the model's stored arrays, for a report to name the
        model it predicted with.

        Returns
        -------
        str
            The 64-character hexadecimal SHA-256 digest.
        """
        return _native_classical(self, "host_bound_hash", (), _CLASSICAL)


class _NativeArchiveLoad:
    __module__ = _FACADE

    @classmethod
    def load(cls, path):
        """Load saved model state from ``path`` into this CPU model class."""
        return _native_classical(cls, "host_archive_load", (path,), _CLASSICAL)


def _register_host_inference_class(cls):
    # glue: ordinary subclass layout metadata is connected at class definition.
    # The package's own host classes are entered by their family module after
    # their native descriptors are installed (`register_inference`), as the
    # one registry did; only an application subclass is entered here.
    if vars(cls).get("__module__") == _FACADE:
        return
    context = _CLASSICAL.get("host_inference_context")
    if context is not None:
        context["classical_public_layouts"][cls] = _native_classical_bridge._layout(
            cls, context["classical_attribute_descriptor"])


_NATIVE_HOST_FITS = {}
_NATIVE_HOST_INITIALIZERS = {}


def _native_host_initializer(method):
    # glue: restore the complete native constructor after mixin class setup.
    _NATIVE_HOST_INITIALIZERS[method.__qualname__] = method
    return method


def _native_host_fit_method(method):
    # glue: the complete native fit owns validation and fitted-state publication.
    method._mojolearn_tracks_fit = True
    _NATIVE_HOST_FITS[method.__qualname__] = method
    return method


def _native_host_inference_method(method):
    # glue: only these complete native methods own fitted/input validation
    # and result publication. Keep ordinary mixin setup for every other
    # inherited method and for overrides on an application subclass.
    method._mojolearn_public_out = True
    method._mojolearn_needs_fit = True
    method._mojolearn_validates = True
    return method


def load_binding(basename):
    """The host binding `basename`, loaded once at a family's setup. An
    unbuilt binding or a failed read-back is kept as its refusal text, raised
    when a prediction needs it (the old lazy `_bind` raised the same
    ImportError at that point)."""
    try:
        return _backend.load_host_module(basename)
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError, OSError) as error:
        return "ImportError: " + str(error)


# Fixed archive metadata only; the compiled owner reads and routes saved
# state for every supported classical, forest and GBDT format. No class is
# entered here: each family's module registers its own.
_native_host_archive_bridge.connect(_CLASSICAL, CLASSICAL_FORMATS)
_native_host_archive_bridge.connect_peer(_CLASSICAL)


# Import-time connection of the explicit CPU prediction owners' shared context.
def _connect_host_inference():
    from types import BuiltinFunctionType, MethodType, FunctionType, MemberDescriptorType, MethodDescriptorType, ModuleType
    from _contextvars import ContextVar
    from ._native_owner_lifetime import connect_owner_context
    from ._labels import ClassLabels
    from ._native_host_owner import _binding
    if type(list.sort) is not MethodDescriptorType:
        raise TypeError("explicit CPU model hashes require a native sorting descriptor")
    context = dict(_CLASSICAL["host_tree_context"])
    context.update(host_inference_entries={},
                   host_inference_class_labels=ClassLabels,
                   host_kde_bytearray_type=bytearray,
                   host_kde_bytes_type=bytes,
                   host_iforest_memoryview_type=memoryview,
                   host_iforest_module_type=ModuleType, host_iforest_module_dict=vars(ModuleType)["__dict__"].__get__,
                   host_iforest_context_type=ContextVar, host_iforest_context_get=ContextVar.get,
                   # iforest_validate's absent-field sentinel (trees_public_iforest_door `_field`),
                   # read when a saved forest loads into HostIsolationForest (smoke 2026-11-15)
                   trees_missing=object(),
                   host_density_object_setattr=vars(object)["__setattr__"],
                   host_hash_list_sort=list.sort,
                   host_hash_field_collection_types=(list, tuple, set, frozenset, dict, str, bytes, bytearray, range),
                   host_hash_noniterable_types=(int, float, bool, complex, type(None)),
                   host_hash_name_sort_types=(str, bytes, int, float, bool, complex, type(None)),
                   host_hash_missing_tobytes_types=(str, bytes, bytearray, list, tuple, dict, set, frozenset, range, int, float, bool, complex),
                   host_density_member_type=MemberDescriptorType,
                   host_density_function_type=FunctionType, host_density_attribute_error=AttributeError,
                   host_kde_sequence_types=(list, tuple, range),
                   # host class -> its inference kind; each family's module enters its own
                   # (`register_inference`)
                   host_inference_kinds={})
    connect_owner_context(context)
    from ._native_iforest_depth import connect as _connect_iforest_depth
    _connect_iforest_depth(context)
    # The established native attribute entry is schema-neutral: it admits
    # the supplied class layout and preserves internal Array/public ndarray
    # publication. It does not select scaler bindings or execute scaler work.
    module = _binding()._module
    attribute = module.standard_scaler_attribute_call
    if not isinstance(attribute, BuiltinFunctionType):
        raise TypeError("explicit CPU model attributes require a native binding entry")
    descriptor = module.classical_attribute_descriptor(MethodType(attribute, context))
    context.update(classical_attribute_descriptor=descriptor, classical_public_layouts={},
                   classical_public_installed=True)
    _CLASSICAL["host_inference_context"] = context


_connect_host_inference()
del _connect_host_inference

#: Every context copied from the saved-model archive context, the archive
#: context first: the prediction context (`_native_host_archive_bridge.connect`),
#: the explicit CPU inference context (a copy of that one) and the three fit-depth
#: warning contexts `_native_iforest_depth.connect` copied from it. A family's
#: fixed archive metadata is entered in all of them (`publish_archive`), as it
#: was when the one registry wrote it before the copies were taken.
_ARCHIVE_COPIES = [_CLASSICAL["host_archive_context"], _CLASSICAL["host_tree_context"],
                   _CLASSICAL["host_inference_context"]]
_ARCHIVE_COPIES.extend(
    setting["sequence_array_warnings"]
    for setting in _CLASSICAL["host_inference_context"]["host_depth_warning_contexts"].values())  # glue: three fixed warning contexts
#: The prediction context and the contexts copied from it.
_TREE_COPIES = _ARCHIVE_COPIES[1:]
# The copies were taken from the neutral context, possibly before `linear_model`
# entered its classes in it: the keys that connection stores reach them too
# (`_classical_owner.publish`), as they did when the copies were taken after it.
_classical_owner.register_copies(_ARCHIVE_COPIES)

# Complete fixed recipes are registered by each family's module after its
# owners and class descriptors have finished setup. Public prediction performs
# no imports. The core host binding (the k-NN prediction operations, and the GP
# classifier's label gather) is the one binding every family's recipes share.
_native_host_archive_predict.connect(_CLASSICAL, load_binding("_mojolearn_core_host"))


def register_basenames(table):
    """Enter one family's GPU family -> host binding rows. A row another
    family entered must name the same binding."""
    for family, basename in table.items():  # glue: a handful of fixed binding names
        if _HOST_BASENAMES.setdefault(family, basename) != basename:
            raise RuntimeError(f"mojolearn: {family} is routed to {_HOST_BASENAMES[family]} and to {basename}")


def publish(**names):
    """Enter a family's host classes (and helper names) in the namespace of
    `mojolearn._classical_host`, the module they are known by (`_FACADE`)."""
    vars(importlib.import_module(_FACADE)).update(names)


def publish_archive(**metadata):
    """Enter one family's fixed archive metadata in the saved-model contexts."""
    for copy in _ARCHIVE_COPIES:  # glue: the fixed saved-model contexts
        copy.update(metadata)


def host_entries(basename, names):
    """Record one family's native CPU prediction entries, once at its import
    (the fixed CPU prediction ABI). An unbuilt binding leaves each name None,
    refused by name when a prediction needs it."""
    from types import BuiltinFunctionType
    try:
        module = _backend.load_host_module(basename)
    except ImportError:
        module = None
    entries = _CLASSICAL["host_inference_context"]["host_inference_entries"]
    for name in names:  # glue: record native entry identities once at import
        entry = getattr(module, name, None)
        if entry is not None and not isinstance(entry, BuiltinFunctionType):
            raise TypeError("explicit CPU prediction requires a native binding entry")
        entries[name] = entry
    return module


def register_formats(formats, cleanup_entries=None):
    """Enter one family's saved formats: format tag -> {estimator name: host
    class}. Once at the family's import, class metadata only: the digest twin
    of each class (`digest_` hashes a CPU twin under the name of the public
    class whose file it loads, _digest_fields.CANONICAL, so a model and its
    loaded copy have one digest on any device), the compiled owner's class
    registry and each class's native finalizer."""
    for fmt, estimators in formats.items():  # glue: the family's fixed saved formats
        if _FORMAT_MODULES.get(fmt) is None or fmt not in CLASSICAL_FORMATS:
            raise RuntimeError(f"mojolearn: the saved format {fmt!r} has no row in _host_common")
        if fmt in _FORMATS:
            raise RuntimeError(f"mojolearn: the saved format {fmt!r} is declared twice")
        _FORMATS[fmt] = dict(estimators)
        _PENDING_FORMATS.pop(fmt, None)
        for public_name, host_class in estimators.items():  # glue: fixed saved estimator class metadata
            _digest_fields.twin(host_class, public_name)
    _native_host_archive_bridge.register(_CLASSICAL["host_archive_context"], _ARCHIVE_COPIES, formats,
                                         cleanup_entries or {})


def register_inference(kinds, layouts=()):
    """Enter one family's explicit CPU inference classes: `kinds` maps each
    class to its inference kind; `layouts` lists the classes that read
    attributes through the shared native descriptor (fixed native prediction
    class layouts)."""
    context = _CLASSICAL["host_inference_context"]
    context["host_inference_kinds"].update(kinds)
    descriptor = context["classical_attribute_descriptor"]
    for cls in layouts:  # glue: fixed native prediction class layouts
        cls.__getattribute__ = descriptor
        context["classical_public_layouts"][cls] = _native_classical_bridge._layout(cls, descriptor)


def register_predictions(classes, recipes, bindings=()):
    """Enter one family's saved-model prediction recipes
    (`_native_host_archive_predict.register`)."""
    _native_host_archive_predict.register(_CLASSICAL, classes, recipes, bindings)


def no_prediction(classes):
    """The recipes of classes whose public interface has neither predict nor
    predict_proba (`_native_host_archive_predict._NO_PREDICTION`)."""
    for name in classes:  # glue: preserve the explicit absent-method schemas
        if name not in _native_host_archive_predict._NO_PREDICTION:
            raise TypeError("saved host prediction requires an explicit native schema for " + name)
    return {name: (None, None) for name in classes}  # glue: a handful of fixed class names


_DOORS_MERGED = []


class _FormatFamily:
    """The waiting record of the saved formats one module registers at its
    import, while that module is not imported (`module` None: the expansion
    doors' routes, not merged yet). The compiled reader returns this very
    object in place of a model when a public loader's file carries such a
    format (bindings/host_archive_native_door.mojo `host_archive_select_pack`);
    the loader recognises it by its exact type, calls `load` and calls the
    reader once more. Nothing is decided from an error's text."""

    __slots__ = ("module",)

    def __init__(self, module):
        self.module = module

    def load(self):
        """Import the module (or merge the doors), once, and withdraw every
        waiting record of it, so the reader's next answer for these formats is
        a model or its own refusal, never this record again."""
        if self.module is None:
            merge_expansion_doors()
            return
        importlib.import_module(__package__ + "." + self.module)
        format_family_loaded(self.module)


def _pending_formats():
    # glue: one waiting record per module of `_FORMAT_MODULES`, under each of
    # its format tags, and one under "*" for the expansion doors. Once, at import.
    records = {}
    pending = {"*": _FormatFamily(None)}
    for fmt, module in _FORMAT_MODULES.items():  # glue: the fixed format tags
        record = records.get(module)
        if record is None:
            record = records[module] = _FormatFamily(module)
        pending[fmt] = record
    return pending


#: format tag -> the waiting record of the module that registers it, for the
#: formats not registered yet. The compiled reader holds this same dictionary
#: (`host_archive_pending_formats`) and looks in it only when a file's format
#: has no registered schema; a registered family's load never reads it. A
#: family's tags leave when it registers (`register_formats`, the tree twins by
#: `format_family_loaded`); "*" leaves when the doors are merged.
_PENDING_FORMATS = _pending_formats()
del _pending_formats
# The public loaders' context only (`host_archive_context`, which is also the
# prediction loaders' context): a class's own `load` names its class and is
# refused as before.
_CLASSICAL["host_archive_context"]["host_archive_pending_formats"] = _PENDING_FORMATS


def format_family_loaded(module):
    """Withdraw the waiting records of the module `module` (a value of
    `_FORMAT_MODULES`): it has registered its saved formats. Once, at that
    module's import."""
    for fmt, owner in _FORMAT_MODULES.items():  # glue: the fixed format tags, once per family
        if owner == module:
            _PENDING_FORMATS.pop(fmt, None)


def merge_expansion_doors():
    """Merge the expansion doors' saved-model routes, once
    (`_classical_host._merge_expansion_doors`), and enter what they declared."""
    if _DOORS_MERGED:
        return
    _DOORS_MERGED.append(True)
    _PENDING_FORMATS.pop("*", None)
    before = set(_FORMATS)
    importlib.import_module(_FACADE)._merge_expansion_doors()
    merged = {fmt: estimators for fmt, estimators in _FORMATS.items() if fmt not in before}  # glue: the doors' declared formats
    if not merged:
        return
    for estimators in merged.values():  # glue: the doors' declared formats
        for public_name, host_class in estimators.items():  # glue: fixed saved estimator class metadata
            _digest_fields.twin(host_class, public_name)
    archive = _CLASSICAL["host_archive_context"]
    classical = archive["host_archive_classical_formats"] + tuple(merged)
    for copy in _ARCHIVE_COPIES:  # glue: the fixed saved-model contexts
        copy["host_archive_classical_formats"] = classical
    _native_host_archive_bridge.register(archive, _ARCHIVE_COPIES, merged, {})
    for estimators in merged.values():  # glue: the doors' declared formats
        # A door's host class has no prediction recipe: refused by name, as the
        # one registry refused it at import.
        register_predictions({cls.__name__: cls for cls in estimators.values()}, {})  # glue: fixed class names


def host_classical_model(path):
    """The host model for a saved classical file, by its `format` and
    `estimator` members. Any other format is refused with the tag it
    carries."""
    result = _native_classical(None, "host_archive_classical_model", (path,), _CLASSICAL)
    if type(result) is _FormatFamily:
        # the file's family was not imported yet: once per family per process
        result.load()
        result = _native_classical(None, "host_archive_classical_model", (path,), _CLASSICAL)
    return result


def host_model(path):
    """Load a saved model for prediction on the CPU.

    Chooses the CPU model from the file's format: a `HostForest` for a random
    forest or extra-trees file, a `HostGBDT` for a `GradientBoosting.save`
    file, or the CPU model for a saved LinearRegression, Ridge, TruncatedSVD,
    LogisticRegression, PCA, NearestNeighbors, KNeighborsClassifier,
    KNeighborsRegressor, StandardScaler, MinMaxScaler, ElasticNet, Lasso,
    KernelRidge, Nystroem or RBFSampler. Any other format raises an error
    naming the format.

    Parameters
    ----------
    path : str or path-like
        The saved model file.

    Returns
    -------
    model
        An object with `predict` (and `predict_proba` for classifiers).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> mojolearn.RandomForestRegressor(n_estimators=20).fit(X, X[:, 0]).save("rf.npz")
    >>> pred = mojolearn.host_model("rf.npz").predict(X)
    """
    result = _native_classical(None, "host_archive_model", (path,), _CLASSICAL)
    if type(result) is _FormatFamily:
        # the file's family was not imported yet: once per family per process
        result.load()
        result = _native_classical(None, "host_archive_model", (path,), _CLASSICAL)
    return result


def host_predict(path, X):
    """Predict on the CPU with a saved model: `host_model(path).predict(X)`.

    Parameters
    ----------
    path : str or path-like
        The saved model file.
    X : array-like of shape (n_samples, n_features)
        Input data.

    Returns
    -------
    Array or list of shape (n_samples,)
        Predictions, as the saved model's `predict` returns them.
    """
    result = _native_classical(None, "host_archive_predict", (path, X), _CLASSICAL)
    if type(result) is _FormatFamily:
        # the file's family was not imported yet: once per family per process
        result.load()
        result = _native_classical(None, "host_archive_predict", (path, X), _CLASSICAL)
    return result


def host_predict_proba(path, X):
    """Class probabilities on the CPU from a saved classifier:
    `host_model(path).predict_proba(X)`.

    Parameters
    ----------
    path : str or path-like
        The saved model file.
    X : array-like of shape (n_samples, n_features)
        Input data.

    Returns
    -------
    Array of shape (n_samples, n_classes)
        Class probabilities.
    """
    result = _native_classical(None, "host_archive_predict_proba", (path, X), _CLASSICAL)
    if type(result) is _FormatFamily:
        # the file's family was not imported yet: once per family per process
        result.load()
        result = _native_classical(None, "host_archive_predict_proba", (path, X), _CLASSICAL)
    return result
