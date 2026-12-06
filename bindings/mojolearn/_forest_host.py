# SPDX-License-Identifier: Apache-2.0
"""CPU inference for saved RandomForest and ExtraTrees models (the forest host
lane, 2026-09-13).

`HostForest.from_file(path)` loads a model written by `RandomForest*.save` or
`ExtraTrees*.save` and predicts on the CPU through `_mojolearn_forest_host`,
compiled with no accelerator target, running whichever of the two inference
engines the archive names (docs/FOREST_INFERENCE_ENGINES.md): the sequential
walk for a `mojolearn-randomforest-1` or `mojolearn-extratrees-1` archive,
and, since lane/forest-groves-cpu-and-speed (2026-09-17), the
`parallel_groves` engine for a `-parallel-groves-1` archive (32 fixed tree
groups, the 16/8/4/2/1 fold, `ensemble/forest_host_groves.mojo`), so a groves
model trained on a GPU infers the GPU groves engine's bits on a CPU. A groves
archive saved under a numeric mode other than `identical` is refused by name,
because this binding computes IDENTICAL bits only. `predict` and
`predict_proba` return exactly what the GPU classes return for the same file.
RF probabilities float32, RF and ET regression float32, ET probabilities
float64, class labels through `_labels.decode_labels`.

This module holds no arithmetic. What it promises is what the gate measured:
tools/forest_host_gate.py compares the host predictions of a recorded model
and fixture against the SHA-256 a GPU run recorded. A CPU on which that gate
has not passed is not certified, whatever this code returns on it.

The binary is loaded by path and not through `_backend.load_set`, because
that selector refuses a binary whose vendor read-back is not a GPU API, and
this one reads back `cpu` by design. WHICH DIRECTORY is still
`_backend.host_module_path`'s answer, so `MOJOLEARN_HOST_DIR` moves this
door along with every other host binding. It did not until
lane/host-path-resolution (2026-09-16), and a process told to use another
set loaded the package's own forest binding here instead, which is why
tools/identity_break.py guards every host prediction against the binary it
asked for. `MOJOLEARN_FOREST_HOST_BINARY` names a different file and still
wins over the directory, which is how the gate loads its sabotage build; a
sabotage build is refused unless `MOJOLEARN_FOREST_HOST_ALLOW_SABOTAGE=1`.
"""
import hashlib
import importlib.machinery
import importlib.util
import os
import weakref

from . import _backend
from ._array import Array
from ._buffer import addr, addr_ro, empty
from . import _digest_fields
from ._mode import CheckMixin as _CheckMixin

_EXTENSION = '_mojolearn_forest_host'
_MODULE_NAME = 'mojolearn._host.' + _EXTENSION


# THE LOADER LIVES IN `_backend` (lane/lazy-imports, 2026-10-10):
# `_buffer._host_native` needs only this binary, and importing this whole
# door from the buffer helpers put its imports in every lane's closure.
def binary_path():
    """The binary this process loads, or would load: the file
    `MOJOLEARN_FOREST_HOST_BINARY` names, else this install's host binding
    of that name (`_backend.door_host_binary_path`)."""
    return _backend.door_host_binary_path(_EXTENSION)


def _load():
    """`_mojolearn_forest_host`, loaded once and read back (`_backend.load_door_host`)."""
    return _backend.load_door_host(_EXTENSION)


# THE BASE HELPERS THIS BINARY ALSO EXPORTS (the forest host lane, 2026-09-13;
# lane-loads-1, 2026-11-28). On a box with this binary and no shared host
# binding, HostForest and HostGBDT convert their inputs and decode their class
# labels through this binary's own seven helpers. The offer is made here, by
# the door, so the shared buffer helpers name no trees binary. Nothing is
# loaded until a helper is missed.
from . import _buffer as _buffer_helpers  # noqa: E402 - beside the loader it registers
_buffer_helpers.register_host_native(_load, _buffer_helpers._FOREST_HOST_NATIVE_KEYS)


#: The sequential archive formats and the family each belongs to; a
#: `-parallel-groves-1` archive of either is the same family under the
#: other engine.
_FORMATS = {
    'mojolearn-randomforest-1': 'rf',
    'mojolearn-extratrees-1': 'et',
}
_GROVES_SUFFIX = '-parallel-groves-1'
#: The binding's family codes for the grove entries.
_ESTIMATORS = {
    'RandomForestClassifier': ('rf', True),
    'RandomForestRegressor': ('rf', False),
    'ExtraTreesClassifier': ('et', True),
    'ExtraTreesRegressor': ('et', False),
}


_MODEL_ARRAYS = (('offsets', '<i4'), ('colid', '<i4'), ('quesval', '<f4'),
                 ('left_child', '<i4'), ('leaves', '<f4'))


class HostForest:
    """A saved random forest or extra-trees model that predicts on the CPU.

    Build one with `HostForest.from_file(path)` from a file written by
    `RandomForestClassifier.save`, `RandomForestRegressor.save`,
    `ExtraTreesClassifier.save` or `ExtraTreesRegressor.save`. Prediction
    runs the inference engine the file names ('sequential' or
    'parallel_groves') and returns what the GPU estimator returns for the
    same file: random forest probabilities as float32, extra-trees
    probabilities as float64, every regression value as float32. The model
    arrays are used exactly as saved, never cast; a file whose tree arrays
    are inconsistent raises `ValueError`.

    Attributes
    ----------
    estimator : str
        Name of the estimator class that saved the model.
    classes_ : list
        Class labels (classifiers only).
    n_classes_ : int
        Number of classes (classifiers only).
    n_features_in_ : int
        Number of features the model expects.
    device : str or None
        The device recorded in the file.
    digest_ : str
        The hash of the model: the `digest_` of the estimator that saved
        the file.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> y = X[:, 0] * 2.0
    >>> mojolearn.RandomForestRegressor(n_estimators=20).fit(X, y).save("rf.npz")
    >>> pred = mojolearn.HostForest.from_file("rf.npz").predict(X)
    """

    #: A predict-only member of a meta-estimator or an explainer (core/forest_member_run.mojo: family 14, kind 2,
    #: the saved model imported from its own arrays; an extra-trees file is the ExtraTrees family's).
    _mojolearn_member = (14, 2)
    _mojolearn_member_predict_only = True

    def __init__(self, *, estimator, offsets, colid, quesval, left_child, leaves,
                 n_features, n_trees, num_outputs, classes=None, device=None,
                 inference_engine='sequential'):
        return _native_host_archive(self, _OP.host_tree_init_forest,
            (estimator, offsets, colid, quesval, left_child, leaves,
             n_features, n_trees, num_outputs, classes, device, inference_engine), _ARCHIVE_CONTEXT)

    @classmethod
    def from_file(cls, path):
        """Load a forest from a file written by a random forest or
        extra-trees `save`.

        The model predicts through the inference engine the file names. A
        model saved with `inference_engine='parallel_groves'` must have been
        saved under `numeric_mode='identical'`; otherwise this raises
        `ValueError`, because the CPU engine computes `identical` results
        only.

        Parameters
        ----------
        path : str or path-like
            The saved model file.

        Returns
        -------
        HostForest
        """
        return _native_host_archive(cls, "host_archive_load", (path,), _ARCHIVE_CONTEXT)

    # `digest_`: the shared estimator property (bindings/mojolearn/_mode.py
    # `CheckMixin.digest_`, one native call), hashed under the public class
    # the file was written by and from the steps that class is hashed by, so
    # a forest and this CPU copy of its file have one digest (fx-audit 32).
    digest_ = _CheckMixin.__dict__["digest_"]

    @property
    def n_trees(self):
        """Number of trees in the model."""
        return _native_host_archive(self, _OP.host_tree_count, (), _ARCHIVE_CONTEXT)

    @property
    def inference_engine(self):
        """The inference engine the file named: 'sequential' or
        'parallel_groves'. Read-only."""
        return _native_host_archive(self, _OP.host_tree_engine, (), _ARCHIVE_CONTEXT)


    def __getstate__(self):
        return _native_host_archive(self, _OP.host_tree_getstate, (), _ARCHIVE_CONTEXT)

    def __setstate__(self, state):
        return _native_host_archive(self, _OP.host_tree_setstate, (state,), _ARCHIVE_CONTEXT)

    def model_sha256(self):
        """SHA-256 hex digest of the model arrays' bytes, in save order.

        Identifies the exact model used for a prediction.
        """
        return _native_host_archive(self, _OP.host_tree_hash, (), _ARCHIVE_CONTEXT)

    def _vote(self, X):
        """The divided vote, `(n_rows, num_outputs)` float32, what the GPU
        bindings' sequential entries return before the Python layer's argmax
        or widening."""
        return _native_host_archive(self, _OP.host_tree_vote, (X,), _ARCHIVE_CONTEXT)

    def predict_proba(self, X):
        """Class probabilities, for classifier models only.

        Returns the same values as the estimator's own `predict_proba`:
        float32 for a random forest, float64 for extra trees, shape
        (n_samples, n_classes). A regressor model raises `AttributeError`.
        """
        return _native_host_archive(self, _OP.host_tree_proba, (X,), _ARCHIVE_CONTEXT)

    def predict(self, X):
        """Predict with the saved model.

        For a classifier, the class with the highest probability (first
        maximum winning) mapped through `classes_`. For a regressor, the mean
        of the trees' predictions, as float32 (a NumPy array when NumPy is
        installed), as the estimator's own `predict` returns it.
        """
        return _native_host_archive(self, _OP.host_tree_predict, (X,), _ARCHIVE_CONTEXT)


# Maintainer note (moved from the docstring): HostGBDT lives in
# `_gbdt_host.py`; the classical and knn host models in the family modules
# `_host_<family>.py`. The public loaders `host_model`, `host_predict` and
# `host_predict_proba` moved whole to the family-neutral `_host_common.py`
# (lane host-glue-split-1, 2026-11-28): every lane's saved-model probe calls
# `mojolearn.host_model`, which resolved to this module and so loaded the tree
# twins and, through `_classical_host`, every family's glue. They are imported
# below under the names this module always held.


# Fixed public archive owner connected at import, after host classes exist.
from ._classical_owner import _native_classical as _native_host_archive, _CLASSICAL as _ARCHIVE_CONTEXT
#: The classical context under the name the compiled gradient-boosting door
#: reads from this module's fields (bindings/trees_public_gbdt_door.mojo
#: `gbdt_host_tree_context`, held key `_CLASSICAL`): the door imports THIS
#: module, whose import registers the tree rows of `host_tree_context` below
#: (lane host-glue-finish-1; it read them from `_classical_host`, which
#: imported this module for that and so loaded it with every host family).
_CLASSICAL = _ARCHIVE_CONTEXT
# Lane ne1-h-labels: operations pass as integer codes from the one native
# table (core/native_operation_codes.mojo), read once at import.
from ._native_ops import codes as _operation_codes  # noqa: E402
_OP = _operation_codes()
# The family-neutral saved-model registry: its import builds the saved-model
# contexts (no class in them), and the tree twins enter their own rows below.
from . import _host_common as _archive_registry  # noqa: E402
# The public loaders under the names this module always held, resolved when
# first named (`__getattr__` below), never at this import: naming one in
# `_host_common` imports every family's host module and merges the expansion
# doors (`_host_common.__getattr__`, lane vsmoke-fix-b), and this module is
# imported by every gradient-boosting door (history-audit-6: the plain import
# here made every forest and boosting import load every host family, mid-way
# through this module's own import).
_PUBLIC_LOADERS = frozenset(("host_model", "host_predict", "host_predict_proba"))


def __getattr__(name):
    if name not in _PUBLIC_LOADERS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_archive_registry, name)
    globals()[name] = value
    return value


def _register_tree_twins():
    # glue: fixed CPU saved-forest classes and binding metadata at import
    # (moved from `_classical_host._host_archive_forest_metadata` and
    # `_connect_forest_twin_layout`; the same steps in the same order).
    import sys
    from types import BuiltinFunctionType
    from . import _gbdt_host, _native_host_archive_bridge, _native_trees_bridge
    from ._native_family_layouts import connect as connect_family_layouts
    from ._native_host_archive_predict import X, call
    module, error = None, ""
    try:
        module = _load()
    except ImportError as unavailable:
        error = str(unavailable)
    formats = {}
    for fmt, family in _FORMATS.items():  # glue: two saved forest families
        classes = {name: HostForest for name, info in _ESTIMATORS.items()  # glue: fixed forest class registry
                   if info[0] == family}
        formats[fmt] = classes
        formats[fmt + _GROVES_SUFFIX] = dict(classes)
    forest_formats = tuple(formats)
    formats[_gbdt_host.GBDT_FORMAT] = {name: _gbdt_host.HostGBDT for name in _gbdt_host.GBDT_ESTIMATORS}  # glue: fixed GBDT archive names
    metadata = dict(host_archive_extra_formats=formats, host_archive_forest_formats=forest_formats,
                    host_tree_classes=(HostForest, _gbdt_host.HostGBDT),
                    host_archive_forest_estimators=dict(_ESTIMATORS),
                    host_archive_forest_binding=module, host_archive_forest_binding_error=error,
                    host_archive_forest_has_groves=isinstance(getattr(module, "forest_host_groves_prepare", None), BuiltinFunctionType),
                    host_archive_gbdt_estimators=dict(_gbdt_host.GBDT_ESTIMATORS),
                    host_archive_gbdt_classification_losses=tuple(_gbdt_host._CLASSIFICATION_LOSSES),
                    host_archive_gbdt_proba_losses=tuple(_gbdt_host._PROBA_LOSSES),
                    # The LOADER of the tree run context the saved models' predicts admit the Forest /
                    # Gbdt member through: called once, at the first hold miss of the process, never at
                    # this import (bindings/member_forest_host_public_door.mojo `host_tree_trees_context`).
                    host_tree_run_context_load=_native_trees_bridge.host_tree_run_context)
    _native_host_archive_bridge.register_forest(_ARCHIVE_CONTEXT["host_archive_context"],
                                                _archive_registry._ARCHIVE_COPIES, _archive_registry._TREE_COPIES,
                                                metadata)
    # glue: once at import, class metadata only (r6-proving, 2026-11-23). The
    # HostForest family layout the digest's family admission reads is taken HERE,
    # after the registration above installed HostForest.__del__ (the grove
    # finalizer), never before it: a snapshot taken earlier refused the class as
    # "changed Python storage hooks", so HostForest.digest_ fell back to the
    # public fields and differed from the saving model's. Every import path of
    # HostForest runs this function before the class is used, so the layout has
    # one definition. HostGBDT's layout is taken here too (lane w3-cleanup,
    # 2026-11-24): every HostGBDT import path runs this module (its tail imports
    # this module's loader).
    connect_family_layouts(sys.modules[__package__], only=(HostForest, _gbdt_host.HostGBDT))
    # the two fixed tree archive owners' prediction recipes
    _archive_registry.register_predictions(
        {"HostForest": HostForest, "HostGBDT": _gbdt_host.HostGBDT},
        {"HostForest": (call(_native_host_archive, "host_tree_predict", _ARCHIVE_CONTEXT, X),
                        call(_native_host_archive, "host_tree_proba", _ARCHIVE_CONTEXT, X)),
         "HostGBDT": (call(_native_host_archive, "host_tree_predict", _ARCHIVE_CONTEXT, X),
                      call(_native_host_archive, "host_tree_proba", _ARCHIVE_CONTEXT, X))})


_register_tree_twins()
del _register_tree_twins

# TreeExplainer's native owner (bindings/trees_explainer_native_door.mojo) reads a
# HostForest's flat arrays; connect the exact class once, at import.
from . import _native_trees_bridge as _explainer_bridge
_explainer_bridge.connect()[1].setdefault("trees_explainer_host_forest", HostForest)
del _explainer_bridge

# glue: once at import, class metadata only. `digest_` of a HostForest is the
# digest of the forest that wrote its file: hashed under the `estimator` the
# file names, through the forest steps of that family, with the engine the
# file named (_digest_fields.forest_steps; fx-audit 32).
_digest_fields.twin_field(HostForest, "estimator")
_digest_fields.schema(HostForest, tuple(
    ("when", "family", family, _digest_fields.forest_steps(fmt, _digest_fields.host_forest_engine(fmt)))
    for fmt, family in _FORMATS.items()))  # glue: the two saved forest families
# The digest reads the instance through the shared family admission. Its
# family layout is NOT taken here (r6-proving, 2026-11-23): the saved-model
# owner's connection in _classical_host installs HostForest.__del__ (the grove
# finalizer), and a layout snapshotted before that install refuses the class
# ("changed Python storage hooks"), so its digest fell back to the public
# fields. That happened whenever _classical_host was imported before this
# module (a CPU GBDT predict connects it). _classical_host takes the layout
# once, right after its connection, whatever module was imported first.
# glue: once at import. This module loads lazily, possibly after the model selection hub connected its marked
# classes: HostForest's predict-only member plan is registered here (lane mf-cal5).
from ._native_msel_more import connect_host_tree_member as _connect_host_tree_member  # noqa: E402
_connect_host_tree_member(HostForest)
del _connect_host_tree_member
