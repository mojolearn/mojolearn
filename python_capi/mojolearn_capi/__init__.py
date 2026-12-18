# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Mojolearn for Python through the core's C library (`libmojolearn_core`), the same way the R, Julia, Rust, Go and
C++ packages reach it.

Estimators keep scikit-learn's names and signatures (`KMeans(n_clusters=3).fit(X).predict(X)`); `X` is passed to the
core as it is when it is a dense array of float32, float64, int32 or int64 (C or Fortran order). Outputs are numpy
arrays when numpy is installed, else `mojolearn.Array` objects (`numpy.asarray` views them without a copy).

The package loads the library of the GPU it finds installed and present, else the CPU library; MOJOLEARN_LIB_NAME
chooses one yourself (a GPU column or the fast mode): see the package README. In `identical` mode, Mojolearn returns the same bits on Apple,
NVIDIA and AMD GPUs.
"""
import sys as _sys
import types as _types

from . import _runtime
# lane old-python-core: the framework front-ends' real package (adapters/: anndata, mudata, max, torch, each imported by
# name), registered BEFORE the manifest's modules below so `adapters.medimage` is laid out inside it, never a plain
# module that would hide the package's __path__
from . import adapters  # noqa: F401  (imports nothing of a framework)
# lane api-fix (api-parity2-a row 50): the packages' install help, `mojolearn.gpu_plugins` (text only, imports nothing)
from . import gpu_plugins  # noqa: F401
from . import _generated_constants as _constants
from . import _generated_estimators as _estimators
from . import _generated_functions as _functions
from ._runtime import (Array, LibraryError, MojolearnError, NotFittedError, UndefinedMetricWarning, column,
                       core_text, core_version, estimator_names, load_model,
                       # lane core9 (mrun-py PRODUCT GAP 1): a model file's format tag (mojolearn_model_format)
                       model_format,
                       # lane old-python-core's ask (via verify-in-core): the old package's public ROCm refusal
                       RocmRuntimeConflict,
                       # lane doors-device (P1): the resident scope as a context manager over resident_open / _close
                       resident,
                       # lane final-adapt: another framework's model description (mojolearn_estimator_new_framework),
                       # as every other adapter offers it
                       from_framework)

__version__ = _constants.__version__

# every method's operation words and every function's id, read ONCE here (each call then looks nothing up)
_runtime._resolve_all(_estimators._METHODS, _functions._FUNCTIONS)

_public = ["Array", "LibraryError", "MojolearnError", "NotFittedError", "UndefinedMetricWarning", "column",
           "core_text", "core_version", "estimator_names", "load_model", "model_format", "RocmRuntimeConflict",
           "resident", "from_framework",
           "__version__"]

# the estimators, and the maker functions of those made by a module-level function (the manifest's python_def:
# make_scorer); the runtime wraps a loaded model or a handle-valued attribute in its class by the core's name
# parity-nn W-NN15 (lane parity): a deprecated public alias (GPT2Tokenizer) is answered by a module __getattr__ that
# warns first, as the old package's; never a plain attribute
_DEPRECATED = dict(getattr(_estimators, "DEPRECATED", {}))
for _name in tuple(_estimators.ESTIMATORS) + tuple(getattr(_estimators, "PUBLIC_DEFS", ())):
    if _name in _DEPRECATED:
        continue
    globals()[_name] = getattr(_estimators, _name)
    _public.append(_name)

# the estimators' public submodules, from the manifest ONLY (mojolearn_capi.linear_model.Ridge as
# mojolearn.linear_model.Ridge; every estimator is also top-level)
_estimator_modules = [(_m, {_n: getattr(_estimators, _n) for _n in _ns if _n not in _DEPRECATED})
                      for _m, _ns in getattr(_estimators, "MODULES", {}).items()]


def _deprecated_getattr(module_name, names):
    """A module `__getattr__` answering the deprecated aliases `names` (DeprecationWarning with the schema's words,
    then the target class), AttributeError for any other missing name."""
    def __getattr__(name):
        if name in names:
            import warnings as _w
            _w.warn(_DEPRECATED[name], DeprecationWarning, stacklevel=2)
            return getattr(_estimators, name)
        raise AttributeError("module %r has no attribute %r" % (module_name, name))
    return __getattr__


if _DEPRECATED:
    __getattr__ = _deprecated_getattr(__name__, frozenset(_DEPRECATED))

# the public functions and constants: top-level ones here, the others in their module (mojolearn_capi.<module>, made
# once here and registered so `import mojolearn_capi.metrics` and `from mojolearn_capi.metrics import r2_score` work)
_modules = {}
for _module, _names in (list(_functions.FUNCTIONS.items()) + list(_constants.CONSTANTS.items())
                        + _estimator_modules):
    if not _module:
        for _n, _v in _names.items():
            globals()[_n] = _v
            _public.append(_n)
        continue
    _m = _modules.get(_module)
    if _m is None:
        _parent = _sys.modules[__name__]
        _path = []
        for _part in _module.split("."):
            _path.append(_part)
            _full = __name__ + "." + ".".join(_path)
            _m = _sys.modules.get(_full)
            if _m is None:
                _m = _types.ModuleType(_full, "The public module `%s` of the Mojolearn core." % ".".join(_path))
                _m.__all__ = []
                _sys.modules[_full] = _m
                setattr(_parent, _part, _m)
            _parent = _m
        _modules[_module] = _m
        if "." not in _module:
            _public.append(_module)
    for _n, _v in _names.items():
        setattr(_m, _n, _v)
        _m.__all__.append(_n)

# (parity-nn W-NN15: each submodule the old package held a deprecated alias in warns there too: tokenizer.GPT2Tokenizer)
for _module, _ns in getattr(_estimators, "MODULES", {}).items():
    _names = frozenset(_n for _n in _ns if _n in _DEPRECATED)
    if _names and _module in _modules:
        _modules[_module].__getattr__ = _deprecated_getattr(_modules[_module].__name__, _names)

# parity-nn W-NN14 (lane parity): a "<Class>.<name>" function is that class's class-level method (BatchSource.seal)
for _cls, _n, _v in getattr(_functions, "CLASS_METHODS", ()):
    setattr(getattr(_estimators, _cls), _n, staticmethod(_v))

# the old package's `mojolearn.exceptions` (its NotFittedError, which is this package's: `from mojolearn.exceptions import
# NotFittedError` keeps catching what an estimator raises)
exceptions = _types.ModuleType(__name__ + ".exceptions", "The exceptions of the package.")
exceptions.NotFittedError = NotFittedError
exceptions.UndefinedMetricWarning = UndefinedMetricWarning
exceptions.MojolearnError = MojolearnError
# lane old-python-core r2: the warning classes of the core's notice categories without a scikit-learn class at hand
exceptions.DataConversionWarning = _runtime.DataConversionWarning
# lane old-python-core r2 F9: notice categories 6 (NumPy's ComplexWarning when NumPy has it, else this class) and 7 (the
# old package's mojolearn._numeric_profile.NumericProfileSpeedWarning)
exceptions.ComplexWarning = _runtime.ComplexWarning
exceptions.NumericProfileSpeedWarning = _runtime.NumericProfileSpeedWarning
exceptions.__all__ = ["NotFittedError", "UndefinedMetricWarning", "MojolearnError", "DataConversionWarning",
                      "ComplexWarning", "NumericProfileSpeedWarning"]
# lane parity: the core's own refusal classes (UnsupportedModel, GradcheckError), top-level, in `exceptions` and in
# the public modules the old package held them in (models / importers.UnsupportedModel, ops.GradcheckError)
for _name, _where in _runtime.EXCEPTION_MODULES.items():
    _cls = _runtime._EXCEPTION_CLASSES[_name]
    globals()[_name] = _cls
    _public.append(_name)
    setattr(exceptions, _name, _cls)
    exceptions.__all__.append(_name)
    for _module in _where:
        _m = _modules.get(_module)
        if _m is None:
            _full = __name__ + "." + _module
            _m = _sys.modules.get(_full)
            if _m is None:
                _m = _types.ModuleType(_full, "The public module `%s` of the Mojolearn core." % _module)
                _m.__all__ = []
                _sys.modules[_full] = _m
                setattr(_sys.modules[__name__], _module, _m)
                _public.append(_module)
            _modules[_module] = _m
        setattr(_m, _name, _cls)
        _m.__all__.append(_name)
_sys.modules[exceptions.__name__] = exceptions
_public.append("exceptions")

__all__ = _public
for _k in ("_module", "_names", "_m", "_name", "_n", "_ns", "_v", "_parent", "_path", "_part", "_full",
           "_estimator_modules", "_where", "_cls", "_n", "_v", "_names"):
    globals().pop(_k, None)
del _k
