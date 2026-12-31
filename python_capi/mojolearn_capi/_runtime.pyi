# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The types of the package's own names and of the classes its estimators, results and objects are made on."""
# Written by hand beside _runtime.py: only what a public signature names. tools/tests/test_python_stubs.py compares every
# class, method and argument here with the module. The stubs of the public modules are generated
# (tools/ops/adapter_templates/python_stubs.py) and import from here.
import abc
from collections.abc import Iterator, Sequence
from os import PathLike
from types import ModuleType
from typing import Any, Literal, NamedTuple

from numpy.linalg import LinAlgError as LinAlgError
from typing_extensions import Self

from ._typing import ArrayLike, JsonValue, Varies


# ---- errors and warnings


# (`code` and `details` are on every error the package raises, Python's own classes too: `code` its stable identifier,
# `details` {error, operation, argument, reason, supported, see}; `_exception` sets them on the error)
class LibraryError(ImportError):
    """The core library is missing, or it is not the one this package was made for."""

    code: str | None
    @property
    def details(self) -> dict[str, Any]: ...


class RocmRuntimeConflict(LibraryError):
    """Two ROCm runtimes would be loaded into one process."""


class NotFittedError(ValueError, AttributeError):
    """Raised when an estimator is used before it is fitted."""


class MojolearnError(RuntimeError):
    """A refusal of the Mojolearn core whose class is not a Python exception class."""

    kind: str
    text: str
    def __init__(self, text: str, kind: str = ...) -> None: ...


class UnsupportedModel(ValueError):
    """A model, or a field of its configuration, that cannot be honoured, refused by name."""

    problems: tuple[tuple[str, str | None, str], ...]
    source: str | None
    def __init__(self, message: str, problems: Sequence[Any] | None = ..., source: str | None = ...) -> None: ...


class GradcheckError(RuntimeError):
    """Raised by `ops.gradcheck` when a backward rule disagrees."""

    mismatches: list[Any]
    report: JsonValue
    def __init__(self, message: str, mismatches: Sequence[Any] | None = ...) -> None: ...


class CrossVendorMismatch(RuntimeError):
    """Two workers disagree, or the group is not a valid split of one step."""


class FitError(RuntimeError):
    """A distribution's `fit` ended without parameters it allows."""


class UNURANError(RuntimeError):
    """A sampler of `stats.sampling` cannot be made of the density given."""


class OdrError(Exception):
    """`odr.ODR.restart` was called before `run`."""


class FortranFormattingError(TypeError, OSError, ValueError):
    """The file ends inside a record: `io.FortranFile`."""


class MatReadError(ValueError):
    """A file that cannot be read as a MATLAB file."""


class MatWriteError(ValueError):
    """An array that a MATLAB file cannot hold."""


class ArffError(OSError, ValueError):
    """The base of the errors of `io.arff`."""


class ParseArffError(ArffError):
    """A line of an ARFF file that cannot be read."""


class ArpackError(RuntimeError):
    """The base of the errors of `sparse.linalg`'s eigenvalue iterations."""


class ArpackNoConvergence(ArpackError):
    """The iteration of `sparse.linalg.eigsh`, `eigs` or `svds` ended before the wanted pairs were found."""

    eigenvalues: Any
    eigenvectors: Any
    def __init__(self, message: str, eigenvalues: Any = ..., eigenvectors: Any = ...) -> None: ...


class ClusterError(RuntimeError):
    """A cluster without an observation: `cluster.vq.kmeans2` with missing='raise'."""


class NegativeCycleError(ValueError):
    """A graph with a cycle of negative weight has no shortest paths."""


class NoConvergence(RuntimeError):
    """`optimize.broyden1` and the solvers like it ended before the tolerance was reached."""


class QhullError(RuntimeError):
    """Points that span no hull, or an interior point that is not inside."""


class UndefinedMetricWarning(UserWarning):
    """A metric is ill-defined for the given data."""


class DataConversionWarning(UserWarning):
    """The input was converted to the form the method takes."""


class EfficiencyWarning(UserWarning):
    """A computation is made on data in a form that costs more than it needs to."""


class SparseWarning(Warning):
    """The base class of the warnings about sparse matrices."""


class SparseEfficiencyWarning(SparseWarning):
    """A sparse matrix is in a format that makes an operation slow."""


class ComplexWarning(RuntimeWarning):
    """Complex values were cast to real and their imaginary part discarded."""


class NumericProfileSpeedWarning(UserWarning):
    """The selected numeric profile takes longer than the default one on this vendor."""


class OptimizeWarning(UserWarning):
    """A notice of `optimize.minimize`."""


class MatrixRankWarning(UserWarning):
    """The matrix is exactly singular, and the solution is NaN: `sparse.linalg.spsolve`."""


class IntegrationWarning(UserWarning):
    """An integral's error is not what was asked."""


class ODEintWarning(UserWarning):
    """`integrate.odeint` stopped before the last time."""


class BadCoefficients(UserWarning):
    """The leading coefficients of a filter are nearly 0."""


class MatWriteWarning(UserWarning):
    """`io.savemat` left a variable out of the file."""


class WavFileWarning(UserWarning):
    """A part of a WAV file is not understood, or the file ends early."""


class LinAlgWarning(RuntimeWarning):
    """A matrix is ill-conditioned or exactly singular, and the answer may not be accurate."""


class ClusterWarning(UserWarning):
    """The observations look like a distance matrix that was not condensed."""


class DegenerateDataWarning(RuntimeWarning):
    """The data are degenerate and a result may not be reliable."""


class ConstantInputWarning(DegenerateDataWarning):
    """An input array is constant, so the statistic is not defined."""


class NearConstantInputWarning(DegenerateDataWarning):
    """An input array is nearly constant, so the statistic may be inaccurate."""


# ---- arrays


class Array:
    """A dense array the core wrote, returned when NumPy is not installed."""

    shape: tuple[int, ...]
    typestr: str
    def __init__(self, buf: Any, typestr: str = ..., shape: Sequence[int] | None = ...) -> None: ...
    @classmethod
    def from_buffer(cls, obj: Any) -> Self:
        """An Array of a buffer-protocol object: a view of a writable, C-contiguous one, else a copy."""
    @classmethod
    def from_list(cls, nested: Sequence[Any], dtype: str = ...) -> Self:
        """A new C-order Array from a (nested) list of Python numbers."""
    def copy(self) -> Self:
        """A new Array with the same dtype, shape and values."""
    def astype(self, dtype: str) -> Self:
        """A converted copy."""
    def reshape(self, *shape: int | tuple[int, ...]) -> Self:
        """A view of the same memory with a new shape (one dimension may be -1)."""
    def ravel(self) -> Self:
        """A 1-D view."""
    def min(self) -> float:
        """Smallest element."""
    def max(self) -> float:
        """Largest element."""
    def sum(self) -> float:
        """Sum of all elements."""
    def argmax(self) -> int:
        """Flat (C-order) index of the first maximum."""
    @property
    def real(self) -> Self: ...
    @property
    def imag(self) -> Self: ...
    @property
    def address(self) -> int: ...
    @property
    def dtype(self) -> str: ...
    @property
    def ndim(self) -> int: ...
    @property
    def size(self) -> int: ...
    @property
    def itemsize(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def strides(self) -> tuple[int, ...]: ...
    @property
    def order(self) -> str: ...
    @property
    def flags(self) -> dict[str, bool]: ...
    @property
    def __array_interface__(self) -> dict[str, Any]: ...
    def __dlpack__(self, *, stream: Any = ..., max_version: Any = ..., dl_device: Any = ..., copy: Any = ...) -> Any: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __arrow_c_array__(self, requested_schema: Any = ...) -> tuple[Any, Any]: ...
    def __arrow_c_schema__(self) -> Any: ...
    def __len__(self) -> int: ...
    def __bool__(self) -> bool: ...
    def __getitem__(self, index: Any) -> Any: ...
    def tolist(self) -> list[Any]: ...
    def tobytes(self) -> bytes: ...
    def __eq__(self, other: object) -> bool: ...


class DLPackTensor:
    """A DLPack tensor over a host array's memory, made by `dlpack_lend`."""

    @property
    def shape(self) -> tuple[int, ...]: ...
    def close(self) -> None:
        """Call the tensor's deleter (once); the array it was lent from is let go."""
    def __enter__(self) -> Self: ...
    def __exit__(self, *exc: Any) -> Any: ...


def dlpack_lend(array: ArrayLike, versioned: bool = ...) -> DLPackTensor:
    """A DLPack tensor over an array's own memory, made with no copy."""


class resident:
    """`with mojolearn.resident():` keeps the large inputs of this thread's GPU calls on the device for the block."""

    min_words: int
    def __init__(self, min_words: int = ...) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, *exc: Any) -> Any: ...
    def stats(self) -> Any:
        """The uploads and hits of this block's scope, by family."""


# ---- the package's own functions


def column() -> dict[str, Any]:
    """The column every estimator of this process runs on: device, vendor, numeric mode and library."""
def core_text(e: BaseException) -> str:
    """The core's full text of an error it raised."""
def core_version() -> str:
    """The version the loaded core library was generated with."""
def estimator_names() -> list[str]:
    """Every estimator name the loaded library describes."""
def load_model(source: str | PathLike[str] | bytes, *, device: Literal["gpu", "cpu"] | None = ...) -> _SavedEstimator:
    """Load any model file written by an estimator's `save` as an estimator of its class."""
def model_format(source: str | PathLike[str] | bytes) -> str:
    """The format tag of a model file, without loading it."""
def from_framework(framework: str, model: str, mode: str, **params: Any) -> _Estimator:
    """Make an estimator from another framework's model description."""


# ---- the estimators' base


class _Estimator:
    """What every estimator has."""

    def close(self) -> None:
        """Free the native state now."""
    def __enter__(self) -> Self: ...
    def __exit__(self, *exc: Any) -> Any: ...
    def get_params(self, deep: bool = ...) -> dict[str, Any]:
        """The estimator's parameters, by name."""
    def set_params(self, **params: Any) -> Self:
        """Set the estimator's parameters."""
    def state_bytes(self) -> bytes:
        """The estimator's state as one block of bytes."""
    def check(self, X: ArrayLike, *, method: str | None = ..., fit: Any = ..., fit_both: bool = ...,
              max_rows: int | None = ..., library: str | None = ...) -> JsonValue:
        """Compare one method's answer on this device with the other device's, bit for bit."""
    def fitted_digest(self) -> str:
        """The identity digest of the fitted estimator."""
    def fitted_training_digest(self) -> str:
        """The digest of how the estimator was trained."""
    @property
    def digest_(self) -> str: ...
    @property
    def training_digest_(self) -> str: ...
    def numeric_mode_used(self) -> Literal["identical", "fast"]:
        """The numeric mode this estimator runs in."""
    def vendor_used(self, *, numeric_mode: Literal["identical", "fast"] | None = ...) -> str:
        """The backend this estimator runs on: 'cpu', 'metal', 'cuda' or 'hip'."""


# (a name for type checkers only: at run time every estimator is an `_Estimator`, and one with no model file refuses these)
class _SavedEstimator(_Estimator):
    """An estimator with a model file."""

    def save(self, path: str | PathLike[str]) -> None:
        """Save the fitted estimator to a model file."""
    def save_bytes(self) -> bytes:
        """The fitted estimator as the bytes of its model file."""
    @classmethod
    def load(cls, path: str | PathLike[str], *, device: Literal["gpu", "cpu"] | None = ...) -> Self:
        """Load an estimator written by `save`."""
    @classmethod
    def load_bytes(cls, data: bytes, *, device: Literal["gpu", "cpu"] | None = ...) -> Self:
        """An estimator from the bytes of its model file."""


# ---- answers


class _Record(dict[str, Any]):
    """A result whose fields are attributes and keys."""

    def __getattr__(self, name: str) -> Any: ...
    def __setattr__(self, name: str, value: Any) -> None: ...
    def check(self, X: ArrayLike, *, method: str | None = ..., fit: Any = ...) -> JsonValue:
        """The report of a check that is not made: a result has no fitted model to compare."""


class _Bunch(dict[str, Any]):
    """A dict whose keys are attributes too."""

    def __getattr__(self, name: str) -> Any: ...


class _IncompatibleKeys(NamedTuple):
    """What `load_state_dict` answers: the names it missed and the names it did not expect."""

    missing_keys: list[str]
    unexpected_keys: list[str]


class _Node:
    """A node of a `WaveletPacket`."""

    path: str
    node_name: str
    level: int
    data: Any


# ---- distributions and objects that hold a fit


class QMCEngine(metaclass=abc.ABCMeta):
    """The type every engine of `stats.qmc` is an instance of."""

    def __init__(self, *args: Any, **kwds: Any) -> None: ...


class _Frozen:
    """A distribution with its parameters held."""

    args: tuple[Any, ...]
    kwds: dict[str, Any]
    dist: Any
    def __init__(self, *args: Any, **kwds: Any) -> None: ...


class _FrozenModule(ModuleType):
    """A distribution's module, which is also called with its parameters."""


class _FittedObject:
    """An object that holds what a fit answered."""

    def __iter__(self) -> Iterator[Any]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, k: Any) -> Any: ...
    def __bool__(self) -> bool: ...


# ---- what a session answers


class SparseTensor(dict[str, Any]):
    """A sparse matrix whose parts are tensors of a Session."""

    def __init__(self, data: Any, indices: Any, indptr: Any, shape: Any, format: Literal["csr", "csc", "coo"] = ...) -> None: ...
    @property
    def format(self) -> str: ...
    @property
    def data(self) -> Any: ...
    @property
    def indices(self) -> Any: ...
    @property
    def indptr(self) -> Any: ...
    @property
    def shape(self) -> Any: ...


class SessionEstimator:
    """An estimator of a session, whose methods take and answer tensors of the session."""

    def __getattr__(self, name: str) -> Varies: ...


class _Functions:
    """The library's functions and estimators on a session's tensors, by their references' names."""

    def __getattr__(self, name: str) -> _Functions: ...
    def __call__(self, *args: Any, **kwargs: Any) -> Varies: ...
