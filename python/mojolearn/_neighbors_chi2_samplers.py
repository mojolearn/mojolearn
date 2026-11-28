# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AdditiveChi2Sampler and SkewedChi2Sampler, the chi-squared kernel feature
maps (bindings/neighbors_semi_native_door.mojo).

Their public names are held by `_expansion_neighbors.py` (and
`kernel_approximation.py`), which imports this module; `_neighbors_common.py`
holds the base and the family owner.
"""
# glue: once at import: the classes keep `mojolearn._expansion_neighbors` as
# their module (`_neighbors_common`).
globals()["__name__"] = __package__ + "._expansion_neighbors"
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP, _XNeighbors

# ====================================================================== AdditiveChi2Sampler
# Reference: scikit-learn `kernel_approximation.py` (AdditiveChi2Sampler,
# `_transform_dense`, 1.9.0). A sparse input gives the dense map's nonzeros
# as csr, as theirs (`_transform_sparse` maps only the stored entries, and a
# zero maps to zeros).
class AdditiveChi2Sampler(_XNeighbors):
    """Approximate feature map for the additive chi-squared kernel.

    A deterministic Fourier sampling of the kernel's feature map, following
    scikit-learn's ``AdditiveChi2Sampler``. Each input feature becomes
    ``2 * sample_steps - 1`` output features. Input must be non-negative;
    negative values raise ``ValueError``. A scipy.sparse input gives a sparse
    (CSR) output. Computation is float32.

    Parameters
    ----------
    sample_steps : int, default 2
        Number of sampling points.
    sample_interval : float or None, default None
        Sampling interval. Required when ``sample_steps`` is not 1, 2 or 3
        (``ValueError`` otherwise); by default 0.8, 0.5 or 0.4 for those.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses
        the process default.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> Z = mojolearn.AdditiveChi2Sampler(sample_steps=2).fit_transform(X)
    """
    # One-call native public methods: the family owner runs the whole lifecycle
    # (providers/python/family_public_lifecycle_pyapi_door.mojo); no _mode wrappers.
    _mojolearn_native_public = True
    # scikit-learn tags, read by `_mode.sklearn_tags`: stateless, non-negative input
    _sklearn_input_tags = {"positive_only": True}
    _sklearn_requires_fit = False

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XNEIGHBORS = 12) and core/xneighbors_member.mojo.
    _mojolearn_member = (12, 5)

    def __init__(self, *, sample_steps=2, sample_interval=None, numeric_mode=None, device=None):
        self.sample_steps = sample_steps
        self.sample_interval = sample_interval
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y=None):
        """Validate the input and the sampling settings.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Training data; must be non-negative (``ValueError`` otherwise).
        y : None
            Ignored.

        Returns
        -------
        self : AdditiveChi2Sampler
            The fitted transformer.
        """
        return _NATIVE(self, _OP.family_xn_semi_achi2_fit, (None, X), _NATIVE_CONTEXT)

    def transform(self, X):
        """Apply the approximate feature map to X.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Non-negative samples (``ValueError`` otherwise).

        Returns
        -------
        X_new : Array or scipy.sparse.csr_matrix of shape (n_samples, n_features * (2 * sample_steps - 1))
            float32; sparse (CSR) when X is sparse.
        """
        return _NATIVE(self, _OP.family_xn_semi_achi2_transform, (None, X), _NATIVE_CONTEXT)

    def fit_transform(self, X, y=None):
        """Fit to X, then transform X: ``fit(X).transform(X)``.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Non-negative training data.
        y : None
            Ignored.

        Returns
        -------
        X_new : Array or scipy.sparse.csr_matrix of shape (n_samples, n_features * (2 * sample_steps - 1))
        """
        return _NATIVE(self, _OP.family_xn_semi_achi2_fit_transform, (None, X), _NATIVE_CONTEXT)

    def get_feature_names_out(self, input_features=None):
        """Output feature names.

        For each input name ``f``: ``additivechi2sampler_f_sqrt``, then for each
        step ``j`` from 1 the ``..._cos{j}`` and ``..._sin{j}`` names.

        Parameters
        ----------
        input_features : list of str or None, default None
            Input feature names; None means ``x0``, ``x1``, ... Its length must
            equal ``n_features_in_`` (``ValueError`` otherwise).

        Returns
        -------
        names : list of str
        """
        return _NATIVE(self, _OP.family_xn_names_achi2, (input_features,), _NATIVE_CONTEXT)


# ====================================================================== SkewedChi2Sampler
# Reference: scikit-learn `kernel_approximation.py` (SkewedChi2Sampler,
# 1.9.0). The weights and offsets come from the device counter-based
# generator (x_neighbors/kfeat_rng.mojo, `x_neighbors_kfeat_schi2_fit_idn`);
# the legacy-RandomState route (`x_neighbors_kfeat_schi2_fit`, sklearn's
# uniforms, pi/2 * u and the offsets in IEEE double rounded once to float32)
# runs only on a binary without the counter-based draw. The inverse sech CDF,
# the log, the product and the cosine run in float32 on the portable spellings.
class SkewedChi2Sampler(_XNeighbors):
    """Approximate feature map for the skewed chi-squared kernel.

    Monte Carlo approximation of the kernel's feature map, following
    scikit-learn's ``SkewedChi2Sampler``. The random weights and offsets are
    drawn from mojolearn's counter-based generator seeded by
    ``random_state``: the same distribution as scikit-learn, reproducible
    for an int seed, but not scikit-learn's exact numbers. Computation is
    float32. Input values at or below ``-skewedness`` raise ``ValueError``.

    Parameters
    ----------
    skewedness : float, default 1.0
        Skewedness parameter of the kernel.
    n_components : int, default 100
        Number of Monte Carlo samples per feature (output dimension); at
        least 1.
    random_state : int, numpy.random.RandomState or None, default None
        Seed for the weights and offsets. A RandomState or None contributes
        one draw that seeds the generator. Anything else raises
        ``ValueError``.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses
        the process default.

    Attributes
    ----------
    random_weights_ : Array of shape (n_features, n_components)
        Random projection weights.
    random_offset_ : Array of shape (n_components,)
        Random offsets.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> Z = mojolearn.SkewedChi2Sampler(n_components=64, random_state=0).fit_transform(X)
    """
    # One-call native public methods: the family owner runs the whole lifecycle
    # (providers/python/family_public_lifecycle_pyapi_door.mojo); no _mode wrappers.
    _mojolearn_native_public = True

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XNEIGHBORS = 12) and core/xneighbors_member.mojo.
    _mojolearn_member = (12, 6)

    def __init__(self, *, skewedness=1.0, n_components=100, random_state=None, numeric_mode=None, device=None):
        self.skewedness = skewedness
        self.n_components = n_components
        self.random_state = random_state
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y=None):
        """Draw the random weights and offsets.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Training data; only its number of features is used.
        y : None
            Ignored.

        Returns
        -------
        self : SkewedChi2Sampler
            The fitted transformer.

        Raises
        ------
        ValueError
            If X has no features, ``n_components`` is below 1, or
            ``random_state`` is not an int, a numpy RandomState or None.
        """
        return _NATIVE(self, _OP.family_xn_semi_schi2_fit, (None, X), _NATIVE_CONTEXT)

    @property
    def random_weights_(self):
        """Random projection weights, shape (n_features, n_components)."""
        # SCHI2_LAZYW: made from z on the first read (one native call:
        # bindings/neighbors_semi_native_door.mojo `schi2_public_weights`, main's
        # kernel and words) when no transform has made it yet. Stored under
        # `_random_weights` (an older pickle's plain attribute still reads).
        return _NATIVE(self, _OP.family_xn_schi2_weights, (), _NATIVE_CONTEXT)

    @random_weights_.setter
    def random_weights_(self, value):
        _NATIVE(self, _OP.family_xn_schi2_set_weights, (value,), _NATIVE_CONTEXT)

    def transform(self, X):
        """Apply the approximate feature map to X.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Samples; every value must be greater than ``-skewedness``
            (``ValueError`` otherwise). Sparse input is densified.

        Returns
        -------
        X_new : Array of shape (n_samples, n_components), float32
        """
        return _NATIVE(self, _OP.family_xn_semi_schi2_transform, (None, X), _NATIVE_CONTEXT)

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
        return _NATIVE(self, _OP.family_xn_semi_schi2_fit_transform, (None, X), _NATIVE_CONTEXT)

    def get_feature_names_out(self, input_features=None):
        """Output feature names: ``skewedchi2sampler0``, ``skewedchi2sampler1``, ...

        Parameters
        ----------
        input_features : None
            Ignored.

        Returns
        -------
        names : list of str
        """
        return _NATIVE(self, _OP.family_xn_names_schi2, (input_features,), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds these classes' public names;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_neighbors")


