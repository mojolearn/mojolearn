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
                       from_framework,
                       # lane w691a: a host array lent as a CPU DLPack tensor by the core, as every other adapter
                       # offers it (C++ mojolearn::dlpack_lend, Rust DlpackTensor::lend, Go LendDLPack, ...)
                       DLPackTensor, dlpack_lend)

__version__ = _constants.__version__

# every method's operation words and every function's id, read ONCE here (each call then looks nothing up)
_runtime._resolve_all(_estimators._METHODS, _functions._FUNCTIONS)

_public = ["Array", "LibraryError", "MojolearnError", "NotFittedError", "UndefinedMetricWarning", "column",
           "core_text", "core_version", "estimator_names", "load_model", "model_format", "RocmRuntimeConflict",
           "resident", "from_framework", "DLPackTensor", "dlpack_lend",
           "__version__"]

# the estimators, and the maker functions of those made by a module-level function (the manifest's python_def:
# make_scorer); the runtime wraps a loaded model or a handle-valued attribute in its class by the core's name
# (lane w520-d1, plan NO_DUPLICATES T5 / T6: the schema has no alias rows any more, so the deprecated-alias
# __getattr__ of parity-nn W-NN15 was deleted with GPT2Tokenizer)
# TOMBSTONE: W520_D1_WAVE1_SECOND_PATHS (removed API) deleted 2026-12-20 by lane w520-d1; code recoverable at
# 064887f131: GPT2Tokenizer and the deprecated-alias __getattr__.
# Restore: ~/mojolearn-evidence/experiments-removed/W520_D1_WAVE1_SECOND_PATHS.patch (docs/TOMBSTONES.md).
for _name in tuple(_estimators.ESTIMATORS) + tuple(getattr(_estimators, "PUBLIC_DEFS", ())):
    globals()[_name] = getattr(_estimators, _name)
    _public.append(_name)

# the estimators' public submodules, from the manifest ONLY (mojolearn_capi.linear_model.Ridge as
# mojolearn.linear_model.Ridge; every estimator is also top-level)
_estimator_modules = [(_m, {_n: getattr(_estimators, _n) for _n in _ns})
                      for _m, _ns in getattr(_estimators, "MODULES", {}).items()]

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

# parity-nn W-NN14 (lane parity): a "<Class>.<name>" function is that class's class-level method (BatchSource.seal)
for _cls, _n, _v in getattr(_functions, "CLASS_METHODS", ()):
    setattr(getattr(_estimators, _cls), _n, staticmethod(_v))

# lane w885: the functions in an ops Session, by the paths their references give them (s.fft.rfft(x), s.median(x)), and
# the estimators by their names (s.PCA(n_components=3), lane w897): the modules that hold functions, the top-level
# functions and the public estimators as attributes of Session; and the sparse matrix whose parts are a session's
# tensors and the estimator that lives in one, beside the Tensor class
_runtime._functions_of(_estimators.Session,
                       sorted({_m.split(".")[0] for _m in _functions.FUNCTIONS if _m})
                       # (what is a method's body outside a session, Array.astype's, has its path alone in one)
                       + [_n for _n in (*_functions.FUNCTIONS.get("", ()), *_functions.METHOD_BODIES.get("", ()),
                                        *_estimators.ESTIMATORS)
                          if not hasattr(_estimators.Session, _n)])
for _cls in (_runtime.SparseTensor, _runtime.SessionEstimator):
    setattr(_modules["ops"], _cls.__name__, _cls)
    _modules["ops"].__all__.append(_cls.__name__)
    _cls.__module__ = _modules["ops"].__name__

# lane w656 (SCIPY_NUMPY_ALIGNMENT T9, decision D4): a distribution's module is also callable, as scipy.stats.norm is:
# stats.norm(loc, scale) is its frozen object (the generated stats_norm_frozen), whose methods are the module's
# functions called with the held arguments; stats.norm.cdf(x, loc, scale) stays the function form. Done once here.
for _module, _cls in getattr(_functions, "FROZEN", {}).items():
    _m = _modules[_module]
    _m.__class__ = _runtime._FrozenModule
    _m._frozen = _cls
    _cls.dist = _m

# lane w779: the objects that hold a fit (interpolate.CubicSpline), placed in their module under their public names; one
# that has its function's name (make_interp_spline) answers what SciPy's does and stands for the plain function
for _module, _names in getattr(_functions, "OBJECTS", {}).items():
    _m = _modules[_module]
    for _n, _v in _names.items():
        _v.__name__ = _v.__qualname__ = _n
        _v.__module__ = _m.__name__
        # (a "ready" one, odr.unilinear, is the object itself)
        setattr(_m, _n, _runtime._ready_object(_v) if "_ready" in getattr(_v, "__dict__", ()) else _v)
        if _n not in _m.__all__:
            _m.__all__.append(_n)

# lane w805: a function that takes a distribution by its name takes the distribution itself too, as SciPy's does
for (_module, _name), _v in getattr(_functions, "TAKES_FROZEN", {}).items():
    _m = _modules[_module]
    setattr(_m, _name, _runtime._takes_frozen(getattr(_m, _name), *_v, __name__))

# lane w805: scipy.stats.qmc.QMCEngine, the type every engine of the manifest's stats.qmc module is an instance of
for _module, _names in _estimator_modules:
    if _module == "stats.qmc":
        for _v in _names.values():
            _runtime.QMCEngine.register(_v)
        _modules[_module].QMCEngine = _runtime.QMCEngine
        _modules[_module].__all__.append("QMCEngine")

# the base classes that objects are instances of (scipy.sparse's sparray and spmatrix) and the tests of a value's class
# (isspmatrix, isspmatrix_csr), as the schema names them
for _names, _made in ((getattr(_functions, "FAMILIES", {}), _runtime._family),
                      (getattr(_functions, "FAMILY_TESTS", {}), _runtime._family_test)):
    for _module, _items in _names.items():
        _m = _modules[_module]
        for _n, _v in _items.items():
            setattr(_m, _n, _made(_n, _m, _v))
            _m.__all__.append(_n)
# scipy.sparse's two warnings, which nothing here raises: a filter written for SciPy finds the names
for _name in ("SparseWarning", "SparseEfficiencyWarning"):
    setattr(_modules["sparse"], _name, getattr(_runtime, _name))
    _modules["sparse"].__all__.append(_name)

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
# lane w641 (T1): notice category 9, SciPy's OptimizeWarning (minimize's unknown options, x0 outside the bounds)
exceptions.OptimizeWarning = _runtime.OptimizeWarning
# audit w656a (T9): notice category 10, SciPy's ConstantInputWarning (pearsonr of a constant input)
exceptions.ConstantInputWarning = _runtime.ConstantInputWarning
exceptions.__all__ = ["NotFittedError", "UndefinedMetricWarning", "MojolearnError", "DataConversionWarning",
                      "ComplexWarning", "NumericProfileSpeedWarning", "OptimizeWarning", "ConstantInputWarning"]
# lane w805: notice category 11 and the base of both, and the three in `stats` too, where SciPy has them (FitError is there
# by the refusal classes' table below)
exceptions.DegenerateDataWarning = _runtime.DegenerateDataWarning
exceptions.NearConstantInputWarning = _runtime.NearConstantInputWarning
exceptions.__all__ += ["DegenerateDataWarning", "NearConstantInputWarning"]
# notice category 13, scikit-learn's EfficiencyWarning (sort_graph_by_row_values of an unsorted graph)
exceptions.EfficiencyWarning = _runtime.EfficiencyWarning
exceptions.__all__ += ["EfficiencyWarning"]
# notice category 23, scikit-learn's ConvergenceWarning (a solver that max_iter ended)
exceptions.ConvergenceWarning = _runtime.ConvergenceWarning
exceptions.__all__ += ["ConvergenceWarning"]
# notice categories 15 to 22, SciPy's own, and each where SciPy has it
exceptions.MatrixRankWarning = _runtime.MatrixRankWarning
exceptions.IntegrationWarning = _runtime.IntegrationWarning
exceptions.ODEintWarning = _runtime.ODEintWarning
exceptions.BadCoefficients = _runtime.BadCoefficients
exceptions.MatWriteWarning = _runtime.MatWriteWarning
exceptions.WavFileWarning = _runtime.WavFileWarning
exceptions.LinAlgWarning = _runtime.LinAlgWarning
exceptions.ClusterWarning = _runtime.ClusterWarning
exceptions.__all__ += ["MatrixRankWarning", "IntegrationWarning", "ODEintWarning", "BadCoefficients", "MatWriteWarning",
                       "WavFileWarning", "LinAlgWarning", "ClusterWarning"]
for _module, _name in (("stats", "DegenerateDataWarning"), ("stats", "ConstantInputWarning"), ("stats", "NearConstantInputWarning"),
                       ("optimize", "OptimizeWarning"), ("sparse.linalg", "MatrixRankWarning"), ("integrate", "IntegrationWarning"),
                       ("integrate", "ODEintWarning"), ("signal", "BadCoefficients"), ("io", "MatWriteWarning"),
                       ("io.wavfile", "WavFileWarning"), ("linalg", "LinAlgWarning"),
                       ("cluster.hierarchy", "ClusterWarning")):
    setattr(_modules[_module], _name, getattr(_runtime, _name))
    _modules[_module].__all__.append(_name)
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
           "_estimator_modules", "_where", "_cls", "_n", "_v", "_names", "_made", "_items"):
    globals().pop(_k, None)
del _k
