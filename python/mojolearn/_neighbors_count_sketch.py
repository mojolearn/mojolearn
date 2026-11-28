# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PolynomialCountSketch (bindings/neighbors_native_unpack.mojo).

Its public name is held by `_expansion_neighbors.py` (and
`kernel_approximation.py`), which imports this module; `_neighbors_common.py`
holds the base and the family owner.
"""
# glue: once at import: the class keeps `mojolearn._expansion_neighbors` as its
# module (`_neighbors_common`).
globals()["__name__"] = __package__ + "._expansion_neighbors"
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP, _XNeighbors, _native_local_method

# ====================================================================== PolynomialCountSketch
class PolynomialCountSketch(_XNeighbors):
    """Polynomial kernel approximation by tensor sketch.

    Maps data to a feature space whose inner products approximate the
    polynomial kernel ``(gamma * <x, y> + coef0) ** degree``, following
    scikit-learn's ``PolynomialCountSketch``. The hash tables are drawn from
    mojolearn's counter-based generator seeded by ``random_state``: the same
    distribution as scikit-learn, reproducible for an int seed, but not
    scikit-learn's exact numbers. The sketches' circular convolution is
    computed directly rather than by FFT. Sparse input is densified;
    computation is float32.

    Parameters
    ----------
    gamma : float, default 1.0
        Kernel coefficient.
    degree : int, default 2
        Degree of the polynomial kernel; at least 1.
    coef0 : float, default 0
        Constant term of the kernel.
    n_components : int, default 100
        Dimension of the output feature space; at least 1.
    random_state : int, numpy.random.RandomState or None, default None
        Seed for the hash tables. A RandomState or None contributes one draw
        that seeds the generator. Anything else raises ``ValueError``.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses
        the process default.

    Attributes
    ----------
    indexHash_ : Array of shape (degree, n_features_hashed), int32
        Output bucket of each input feature, per degree.
    bitHash_ : Array of shape (degree, n_features_hashed), int32
        Sign (-1 or 1) of each input feature, per degree.
        ``n_features_hashed`` is ``n_features + 1`` when ``coef0 != 0``,
        else ``n_features``.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> Z = mojolearn.PolynomialCountSketch(n_components=64, random_state=0).fit_transform(X)
    """

    #: `device=None | "gpu" | "cpu"`: every operation takes its image from the estimator's binding route
    #: (providers/python/estimator_binding_pyapi_door.mojo); the check runs both devices in this process.
    _mojolearn_device = True

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XNEIGHBORS = 12) and core/xneighbors_member.mojo.
    # An int random_state only (a RandomState or None keeps the estimator's own doors).
    _mojolearn_member = (12, 4)

    def __init__(self, *, gamma=1.0, degree=2, coef0=0, n_components=100, random_state=None):
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.n_components = n_components
        self.random_state = random_state

    @_native_local_method
    def fit(self, X, y=None):
        """Draw the hash tables.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Training data; only its number of features is used.
        y : None
            Ignored.

        Returns
        -------
        self : PolynomialCountSketch
            The fitted transformer.

        Raises
        ------
        ValueError
            If ``degree`` or ``n_components`` is below 1, or ``random_state`` is
            not an int, a numpy RandomState or None.
        """
        return _NATIVE(self, _OP.family_xn_pcs_fit, (None, X, y), _NATIVE_CONTEXT)

    @_native_local_method
    def transform(self, X):
        """Map X to the sketched feature space.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Samples; the number of features must match ``fit`` (``ValueError``
            otherwise). Sparse input is densified.

        Returns
        -------
        X_new : Array of shape (n_samples, n_components), float32
        """
        return _NATIVE(self, _OP.family_xn_pcs_transform, (None, X), _NATIVE_CONTEXT)

    @_native_local_method
    def fit_transform(self, X, y=None):
        """Fit to X, then transform X: ``fit(X).transform(X)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : None
            Ignored.

        Returns
        -------
        X_new : Array of shape (n_samples, n_components), float32
        """
        return _NATIVE(self, _OP.family_xn_pcs_fit_transform, (None, X, y), _NATIVE_CONTEXT)

    def get_feature_names_out(self, input_features=None):
        """Output feature names: ``polynomialcountsketch0``, ``polynomialcountsketch1``, ...

        Parameters
        ----------
        input_features : None
            Ignored.

        Returns
        -------
        names : list of str
        """
        return _NATIVE(self, _OP.family_xn_pcs_feature_names, (input_features,), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds this class's public name;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_neighbors")


