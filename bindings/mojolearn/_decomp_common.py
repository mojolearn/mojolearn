# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The decomposition family's common glue: the imports every decomposition module takes, the parameter
base of every decomposition estimator (`_Base`), the `device=` door (`_DeviceDoor`) and the table of
compiled doors it reads (`_DEVICE_DOORS`).

The decomposition estimators live one module per native owner (lane py-algo-b3, 2026-11-28):
`_decomp_ipca` (IncrementalPCA), `_decomp_jl` (johnson_lindenstrauss_min_dim), `_decomp_owner` (the
random projections, NMF, FastICA, FactorAnalysis, LatentDirichletAllocation), `_decomp_linalg`
(lu_factor, lu_solve, solve, lstsq, randomized_svd), `_decomp_pls` (PLSRegression, PLSCanonical, CCA),
`_decomp_dl` (dictionary learning, sparse PCA, SparseCoder, sparse_encode), `_decomp_manifold` (Isomap,
ClassicalMDS, MDS, LocallyLinearEmbedding), `_decomp_mcd` (MinCovDet, EllipticEnvelope), `_decomp_als`
(AlternatingLeastSquares). `_expansion_decomp` is the door that names them all. This module holds no
estimator, connects no native owner and does no arithmetic.
"""
from ._mode import SklearnTagsMixin, available_if, _PARAMS_METADATA, _PARAMS_METADATA_CONTEXT
from ._native_declared_params import ENTRY as _DECLARED_PARAMS_SET, CONTEXT as _DECLARED_PARAMS_CONTEXT


_BINDING = "_mojolearn_x_decomp"


class _Base(SklearnTagsMixin):
    _parameters = ()

    def get_params(self, deep=True):
        """Return this estimator's constructor parameters.

        Parameters
        ----------
        deep : bool, default True
            Accepted for scikit-learn compatibility; it has no effect.

        Returns
        -------
        dict
            Parameter name to current value.
        """
        # The declared decomposition schema has always ignored `deep`.
        return _PARAMS_METADATA(self, False, _PARAMS_METADATA_CONTEXT)

    def set_params(self, **params):
        """Set constructor parameters by keyword.

        Raises
        ------
        ValueError
            If a keyword is not a parameter of this estimator.

        Returns
        -------
        self
        """
        return _DECLARED_PARAMS_SET(self, params, _DECLARED_PARAMS_CONTEXT)

    # The base `fit_transform` composition is deleted (lane py-tail-2, 2026-11-15): every package
    # class on this base with a `transform` defines its own (one native call); the private
    # intermediate `_SparseCoding` is never instantiated.

    def _check(self, attr="components_"):
        if not hasattr(self, attr):
            raise RuntimeError(f"{type(self).__name__} is not fitted; call fit first")


class _DeviceDoor:
    """`device=None | "gpu" | "cpu"` for a decomposition class with a Python
    constructor: the value is checked in compiled code where it is given (the
    constructor, `set_params`), which also drops the estimator's native route,
    and is read once when the route is next resolved. No public call reads it."""
    # The check runs the same estimator on the other device, in this process.
    _mojolearn_device = True
    #: The key of this class's compiled door in `_DEVICE_DOORS`.
    _device_door = None

    def _device_set(self, device):
        # glue: one native call; refused in words before anything changes
        call, context = _DEVICE_DOORS[self._device_door]
        call(self, "device_set", (device,), context)

    # No set_params here (fx-tooltests, 2026-11-21): the shared declared
    # setter (`_Base.set_params`, one native call) checks a new `device` in the
    # shared words and drops the estimator's route itself
    # (bindings/declared_params_native_door.mojo). An override
    # here ran that check and the route drop twice, in two calls, and took
    # every class below off the native declared-setter plan
    # (_native_declared_params.connect pins `_Base.set_params`).

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the
            compiled binary the estimator uses.
        """
        call, context = _DEVICE_DOORS[self._device_door]
        return call(self, "vendor_used", (), context)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        call, context = _DEVICE_DOORS[self._device_door]
        return call(self, "numeric_mode_used", (), context)


# glue: the compiled door of each class that takes `device=` (`_DeviceDoor`),
# by its `_device_door` key; read by the constructor, `set_params` and
# `vendor_used`. Each owner module enters its own door once, at its import,
# after connecting it (`_decomp_ipca` "ipca", `_decomp_owner` "decomp",
# `_decomp_mcd` "mcd", `_decomp_dl` "dl"); the single hub module built the same
# four entries at its end.
_DEVICE_DOORS = {}
