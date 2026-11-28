# SPDX-License-Identifier: Apache-2.0
"""``set_output``: ``transform`` and ``fit_transform`` results as pandas,
Polars or Arrow tables, for the transformers that name their output columns
(``get_feature_names_out``)."""
# lane frame-output-1 (2026-11-28; Andrew: DataFrames are "just in the python
# boundary", not an adapter). The work is native (bindings/frame_output_pack.mojo,
# registered in the shared host owner `_mojolearn_tokenizer_host`): `set_output` is
# one binding call, and so is a call of the `FrameOutputMethod` it stores in the
# instance dictionary under `transform` / `fit_transform`. An estimator that never
# calls `set_output` holds no such entry and runs exactly as before: every attribute
# door already probes the instance dictionary before it binds the class method.
#
# `_mode.PublicOutputsMixin.__init_subclass__` gives `set_output` to each class that
# defines `get_feature_names_out` (subclasses inherit it), once, at class creation.
#
# This module is the caller of the wrapped method, and the wrapped method must give
# it what it gives the user (a NumPy array when NumPy is loaded, not the package's
# internal `Array`): the caller rule of the doors (bindings/classical_caller_unpack.mojo,
# _mode._caller_outside) reads this marker.
__mojolearn_user_boundary__ = True

from types import BuiltinFunctionType

from ._native_host_owner import _binding

__all__ = []


class FrameOutputMethod(tuple):
    """``transform`` or ``fit_transform`` of an estimator configured with
    ``set_output``: called like the method, it returns the method's result as
    the chosen table.

    Holds ``(estimator, method name, table kind)``; it pickles and copies with
    its estimator.
    """

    __slots__ = ()
    # Read by the native owner release (bindings/native_owner_lifetime_door.mojo):
    # this record owns nothing but its estimator and two names.
    _mojolearn_frame_output = True

    def __call__(self, *args, **kwargs):
        return _CALL(self, args, kwargs, _CONTEXT)


def set_output(self, *, transform=None):
    """Choose the container ``transform`` and ``fit_transform`` return.

    Parameters
    ----------
    transform : {"default", "pandas", "polars", "arrow"} or None, default None
        ``"pandas"``: a ``pandas.DataFrame``; ``"polars"``: a
        ``polars.DataFrame``; ``"arrow"``: a ``pyarrow.Table``. The columns are
        named by ``get_feature_names_out()``; with ``"pandas"`` the rows keep
        the index of a pandas input. ``"default"`` returns arrays again.
        ``None`` leaves the setting unchanged. The values are the same as the
        array output's.

    Returns
    -------
    self : estimator
        The estimator.

    Raises
    ------
    ValueError
        If ``transform`` is not one of the values above.
    ImportError
        If the library of the chosen table is not installed.

    Examples
    --------
    >>> import numpy as np
    >>> import mojolearn
    >>> X = np.random.default_rng(0).normal(size=(20, 3)).astype(np.float32)
    >>> imputer = mojolearn.KNNImputer().set_output(transform="pandas")
    >>> list(imputer.fit_transform(X).columns)
    ['x0', 'x1', 'x2']
    """
    return _SET(self, transform, _CONTEXT)


def _connect():
    # glue: the two compiled entries and their context, connected once at import
    module = _binding()._module
    entries = (module.frame_output_set_native_call, module.frame_output_call_native_call)
    if type(entries[0]) is not BuiltinFunctionType or type(entries[1]) is not BuiltinFunctionType:
        raise TypeError("set_output requires its compiled entries")
    return entries[0], entries[1], dict(method_type=FrameOutputMethod, libraries={})


_SET, _CALL, _CONTEXT = _connect()
