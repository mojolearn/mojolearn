# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Maintainer notes (lane nf-portfolio-rsf, 2026-12-01): the random survival forest of the survx family. Each public
# method is ONE native call, `_DOOR(op, args, _CONTEXT)`: the compiled door `x_survx_rsf_call`
# (bindings/survx_rsf_door.mojo, in both of its bindings) admits the arguments, makes every refusal, selects the image
# (`_mojolearn_x_survx_rsf`, or its CPU column `_mojolearn_x_survx_rsf_host` for device="cpu") and runs the table
# "mojolearn.survx_rsf.v1" with the GIL released. The trees are grown by the random forest's own builder
# (survx/rsf_objective.mojo). REGISTRATION: `mojolearn.survx` re-exports RandomSurvivalForest
# (survx/REGISTRATION_RSF.md).
"""Random survival forests."""
from . import _backend as _rsf_backend
from . import _native_family_bridge as _rsf_bridge
from ._mode import CheckMixin, SklearnTagsMixin

__all__ = ["RandomSurvivalForest"]

_rsf_bridge.connect_bindings("_mojolearn_x_survx_rsf")
_CONTEXT = _rsf_bridge.shared_context()


def _connect():
    # glue: the door of the default tier's image, read once at import from the connection record
    record = _CONTEXT["family_binding_connections"]["_mojolearn_x_survx_rsf"][_rsf_backend.default_mode()]
    if len(record) == 1:
        reason = record[0]

        def unavailable(*args):
            raise ImportError("mojolearn.survx.RandomSurvivalForest needs the compiled _mojolearn_x_survx_rsf "
                              "binding: " + reason)
        return unavailable
    return record[0].x_survx_rsf_call


_DOOR = _connect()

_PARAMS = ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features", "bootstrap",
           "max_samples", "random_state", "n_bins", "max_leaf_nodes", "min_impurity_decrease", "device")


class RandomSurvivalForest(CheckMixin):
    """A random survival forest: an ensemble of survival trees grown with the log-rank splitting rule.

    Follows scikit-survival's ``RandomSurvivalForest``: each tree is grown on a bootstrap sample, each split chosen
    among a random subset of the features to maximize the log-rank statistic between the two children, and each
    leaf holds the Nelson-Aalen cumulative hazard and the Kaplan-Meier survival of its samples. The forest's
    predictions average the leaves a sample reaches over the trees. As in Mojolearn's random forests, the
    thresholds are searched over at most ``n_bins`` quantiles of each feature.

    Parameters
    ----------
    n_estimators : int, default 100
        The number of trees.
    max_depth : int or None, default None
        The deepest a tree grows; None is unlimited.
    min_samples_split : int, default 6
        The fewest samples a node needs to be split.
    min_samples_leaf : int, default 3
        The fewest samples each child of a split must hold.
    max_features : {'sqrt', 'log2'}, int, float or None, default 'sqrt'
        The features considered at each split: a count, a fraction, or all of them (None).
    bootstrap : bool, default True
        Grow each tree on a bootstrap sample.
    max_samples : int, float or None, default None
        The size of each bootstrap sample: a count, a fraction of the samples, or all of them (None).
    random_state : int or None, default None
        The seed of the bootstrap and feature draws. None is 0, so a fit is reproducible.
    n_bins : int, default 128
        The most candidate thresholds per feature (its quantiles).
    max_leaf_nodes : int or None, default None
        The most leaves a tree grows; None is unlimited.
    min_impurity_decrease : float, default 0.0
        A split is made only when its log-rank statistic exceeds this value.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Attributes
    ----------
    unique_times_ : Array of shape (n_unique_times,), float32
        The distinct event times of the training data, ascending: the times at which the predicted functions are
        given.
    n_features_in_ : int
        The number of features seen during fit.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.standard_normal((200, 4)).astype(np.float32)
    >>> y = np.zeros(200, dtype=[("event", "?"), ("time", "<f8")])
    >>> y["time"] = rng.exponential(np.exp(-X[:, 0]))
    >>> y["event"] = rng.random(200) < 0.7
    >>> rsf = mojolearn.survx.RandomSurvivalForest(n_estimators=50, random_state=0).fit(X, y)
    >>> rsf.predict_survival_function(X[:3]).shape == (3, len(rsf.unique_times_))
    True
    """

    # The public module (lane PYFIX-E, 2026-12-05): `mojolearn.survx` re-exports this class (survx/REGISTRATION_RSF.md
    # "Public name: mojolearn.survx.RandomSurvivalForest"), and every survx name reports that module
    # (test_survx_boundary.py::test_public_names_reach_the_module), as the host surface already names it
    # ("survx.RandomSurvivalForest"). Pickles then name the public path; the old path still imports.
    __module__ = "mojolearn.survx"

    # `device=` runs the forest on the GPU or the CPU from one fitted state held in the instance dictionary (the
    # node arrays and the curves), so `check` hands that state to its other-device twin (_check_both.py `on_device`;
    # lane verify-fix, 2026-12-04: without it `check` looked for a save, and check-generic-survx read NOT RUN)
    _mojolearn_device = True

    def __init__(self, n_estimators=100, *, max_depth=None, min_samples_split=6, min_samples_leaf=3,
                 max_features="sqrt", bootstrap=True, max_samples=None, random_state=None, n_bins=128,
                 max_leaf_nodes=None, min_impurity_decrease=0.0, device=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.random_state = random_state
        self.n_bins = n_bins
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.device = device

    # scikit-learn's tag protocol and fitted test (lane tfix-c, 2026-12-05): the two methods of _mode.SklearnTagsMixin,
    # taken without its subclass hooks, so `clone`, `Pipeline`, `GridSearchCV` and `check_is_fitted` accept the forest
    # as they accept scikit-survival's (an sklearn BaseEstimator). Read only when scikit-learn asks; nothing per call.
    __sklearn_tags__ = vars(SklearnTagsMixin)["__sklearn_tags__"]
    __sklearn_is_fitted__ = vars(SklearnTagsMixin)["__sklearn_is_fitted__"]

    def get_params(self, deep=True):
        """The estimator's parameters, by name.

        Returns
        -------
        dict
        """
        return _DOOR(3, (self, _PARAMS), _CONTEXT)

    def set_params(self, **params):
        """Set the estimator's parameters.

        Returns
        -------
        self
        """
        return _DOOR(4, (self, _PARAMS, params), _CONTEXT)

    def vendor_used(self, *, numeric_mode=None):
        """The backend this forest runs on.

        Parameters
        ----------
        numeric_mode : {'identical', 'fast'}, optional
            The mode of the calls asked about, as given to `fit` and `predict`; None is this installation's default.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` forest or a CPU-only installation, otherwise this installation's
            vendor (``'metal'``, ``'cuda'`` or ``'hip'``), read from the compiled binary the forest's calls use.
        """
        return _DOOR(5, (self, numeric_mode, self.device), _CONTEXT)

    def fit(self, X, y, *, numeric_mode=None):
        """Grow the forest.

        Parameters
        ----------
        X : array_like of shape (n_samples, n_features)
            The features.
        y : structured array of shape (n_samples,)
            Two fields, the event indicator (bool or 0/1) then the observed time, as
            ``sksurv.util.Surv.from_arrays(event, time)`` makes it.
        numeric_mode : {'identical', 'fast'}, optional
            The numeric tier; None uses the package default.

        Returns
        -------
        self
        """
        return _DOOR(1, (self, X, y, self.n_estimators, self.max_depth, self.min_samples_split,
                         self.min_samples_leaf, self.max_features, self.bootstrap, self.max_samples,
                         self.random_state, self.n_bins, self.max_leaf_nodes, self.min_impurity_decrease,
                         numeric_mode, self.device), _CONTEXT)

    def predict(self, X, *, numeric_mode=None):
        """The risk score of each sample: the sum of its predicted cumulative hazard over the event times
        (scikit-survival's ``predict``). Higher is riskier.

        Parameters
        ----------
        X : array_like of shape (n_samples, n_features)

        Returns
        -------
        Array of shape (n_samples,), float32
        """
        return _DOOR(2, (self, X, 0, True, numeric_mode, self.device), _CONTEXT)

    def predict_cumulative_hazard_function(self, X, return_array=True, *, numeric_mode=None):
        """The cumulative hazard of each sample at `unique_times_`, the average over the trees of the
        Nelson-Aalen estimate of the leaf it reaches.

        Parameters
        ----------
        X : array_like of shape (n_samples, n_features)
        return_array : bool, default True
            Must be True: the functions are returned as one array (scikit-survival's ``return_array=True``).

        Returns
        -------
        Array of shape (n_samples, n_unique_times), float32
        """
        return _DOOR(2, (self, X, 1, return_array, numeric_mode, self.device), _CONTEXT)

    def predict_survival_function(self, X, return_array=True, *, numeric_mode=None):
        """The survival probability of each sample at `unique_times_`, the average over the trees of the
        Kaplan-Meier estimate of the leaf it reaches.

        Parameters
        ----------
        X : array_like of shape (n_samples, n_features)
        return_array : bool, default True
            Must be True (see `predict_cumulative_hazard_function`).

        Returns
        -------
        Array of shape (n_samples, n_unique_times), float32
        """
        return _DOOR(2, (self, X, 2, return_array, numeric_mode, self.device), _CONTEXT)


# The class reports `mojolearn.survx` (above), and the package's class connections give a device row to a class in
# the module its `__module__` names: an import of this module alone loads `mojolearn.survx` too, in the same
# outermost import, so the class is connected whichever module is imported first (survx imports this one; here it is
# already defined, so the cycle is safe). Once per process.
from . import survx as _survx  # noqa: E402,F401
