# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TreeExplainer, KernelExplainer and PermutationExplainer
(bindings/trees_explainer_native_door.mojo, bindings/trees_agnostic_native_door.mojo).

Their public names are held by `_expansion_trees.py`, which imports this
module and connects their native constructors; `_trees_common.py` holds the
base and the owner.
"""
from ._trees_common import _TREES, _TREES_CONTEXT, _OP, _TreesEnsembleBase

# -------------------------------------------------------------------- SHAP
# TreeExplainer: the `shap` package's exact path-dependent TreeSHAP
# (`shap/explainers/_tree.py` -> `shap/cext/tree_shap.h`), restated in
# xtrees/shap.mojo (float32, per-leaf paths, fixed folds) over this
# library's flat forests (RandomForest*, ExtraTrees*, DecisionTree*) and
# DART, on the device on GPU installs. Lane shap-gbdt-1: GradientBoosting (and
# its two adapters) through the imported-model path: its model text converted
# once per explainer (xtrees/tree_import.mojo `gbdt_text_load`). DEVIATION: the node cover is the
# count of BACKGROUND rows (`data`, required) reaching each node, since the
# flat forest stores no instance counts. KernelExplainer and
# PermutationExplainer: cuML's `explainer/kernel_shap.cu` and
# `permutation_shap.cu` build the coalition datasets; the sampling and the
# solve follow `shap`'s KernelExplainer (`_kernel.py`: full enumeration of
# the small coalition sizes, then weighted sampling of the rest, the
# efficiency-constrained weighted least squares) and PermutationExplainer
# (`_permutation.py`: forward then backward passes over each permutation).
# Lane cgr2-metrics-shap: every step but the model call runs on the device
# over a chunk of rows at once (xtrees/agnostic*.mojo). DEVIATIONS: draws
# come from the lane's counter RNG; KernelExplainer's sampled coalitions are
# pairs (a draw and its complement) without de-duplication (cuML's
# schedule), carries no l1 feature selection (`l1_reg` is refused) and
# treats every feature as varying.
# GPU installs run it on the device (xtrees/shap_device.mojo), CPU-only
# installs on the host (xtrees/shap_host.mojo); both run the units of
# xtrees/shap.mojo in the same fixed orders, so the values are the same
# bits on every column. Float32 throughout (Metal has no float64).


# `explainer.check(X, method="shap_values")` (`_mode.CheckMixin`, `_check_both.on_device`). The three explainers take
# `device=` (bindings/trees_route_boundary_door.mojo `trees_explainer_device`, the CPU table set beside the device
# one), but did not declare it, so check took the save path, found no save and reported NOT RUN on every
# installation (L40S smoke of round 12, check-generic-trees: "KernelExplainer has no save, so the CPU side has
# nothing to load"; lane smoke4-recipes-1, 2026-12-01). They now declare it, as ImportedTreeModel does. The twin
# cannot be the default one: its constructor parameters are moved UNFITTED (`_moved(..., fitted=False)`, right for a
# meta-estimator's members), and an explainer's `model` is a fitted model that must be queried where it was fitted
# (core/function_device_fitted.mojo). So the twin is the same explainer on `device` around the same fitted model
# moved to `device` with its fitted state (`on_device`); a model that does not take `device=` is handed as it is and
# the explainer's own admission decides. There is no fitted state beside the constructor data to hand over.
# Check tooling only: no fit, shap_values or other operation calls this.
def _explainer_device_twin(self, device):
    from ._check_both import on_device, takes_device
    params = dict(self.get_params(deep=False))
    model = params.get("model")
    if takes_device(model):
        params["model"] = on_device(model, device)
    params["device"] = device
    return type(self)(**params)


class TreeExplainer(_TreesEnsembleBase):
    """Exact SHAP values for mojolearn tree models.

    Computes the exact path-dependent TreeSHAP of the ``shap`` package, and its
    SHAP interaction values, for a fitted ``RandomForestClassifier``,
    ``RandomForestRegressor``, ``ExtraTreesClassifier``, ``ExtraTreesRegressor``,
    ``DecisionTreeClassifier``, ``DecisionTreeRegressor``, ``DARTClassifier``,
    ``DARTRegressor``, ``GradientBoosting``, ``GradientBoostingClassifier``,
    ``GradientBoostingRegressor`` or ``ImportedTreeModel`` (an XGBoost or
    LightGBM model). On GPU installs it runs on the device. Values are float32.

    Differs from ``shap``: the mojolearn forests, decision trees and DART models
    store no per-node training counts, so for them ``data`` is required and
    each node's cover is the number of background rows that reach it. For an ``ImportedTreeModel``, ``data``
    may be None: the node covers stored in the model file are used (XGBoost's
    hessian sums, LightGBM's training counts), as XGBoost's ``pred_contribs``
    and LightGBM's ``pred_contrib`` use them; with ``data`` the background
    counts are used instead. An imported model is explained in margin space.

    A gradient-boosting model (``GradientBoosting`` and its two adapters) is
    explained in raw-score space, one output per column of ``predict``'s raw
    scores (a multi-class model has one output per class). ``data`` is
    optional when the model stores leaf weights (Depthwise and Lossguide
    models); SymmetricTree models store none, so for them ``data`` is required.
    A missing value goes where ``predict`` sends it (``nan_mode``), and a NaN
    in a feature that had none in training raises ``ValueError``, as
    ``predict`` does. Models fitted with ``cat_features`` raise
    ``NotImplementedError``.

    Parameters
    ----------
    model : estimator
        A fitted mojolearn tree model from the list above. Any other model
        raises ``NotImplementedError``; an unfitted DART model raises
        ``RuntimeError``.
    data : array of shape (n_background, n_features), default None
        Background rows that define the node covers. Required for the
        mojolearn forests (None raises ``NotImplementedError``); optional
        for an ``ImportedTreeModel`` (None uses the covers in its file, and
        raises ``NotImplementedError`` when the file stores none) and for a
        gradient-boosting model that stores leaf weights.
    model_output : {"raw"}, default "raw"
        Only the raw model output is explained; other values raise
        ``NotImplementedError``.
    feature_perturbation : {"tree_path_dependent", "auto"}, default "tree_path_dependent"
        Only the path-dependent algorithm is available, so the default is
        ``"tree_path_dependent"`` (``shap``'s default is ``"auto"``).
        ``"auto"`` is accepted with ``data=None``, where ``shap`` also runs the
        path-dependent algorithm; with ``data`` it means ``shap``'s
        interventional algorithm and raises ``NotImplementedError``, as
        ``"interventional"`` does.
    feature_names : list of str or None, default None
        Kept as the ``feature_names`` attribute.
    approximate : bool, default False
        Must be False (Saabas' approximation is not available).
    link : None or "identity", default None
        The raw output is explained; other links raise ``NotImplementedError``.
    linearize_link : bool or None, default None
        Accepted; it only matters for a non-identity link.
    device : {None, "gpu", "cpu"}, default None
        Where the explanation runs. None uses this installation's device,
        ``"cpu"`` runs on the CPU and ``"gpu"`` requires a GPU installation.
        Other values raise ``ValueError``.

    Attributes
    ----------
    expected_value : float or array of shape (n_outputs,)
        The base value the SHAP values add up from: a float for one output,
        else a float32 array.
    n_outputs_ : int
        Number of model outputs explained.
    n_features_in_ : int
        Number of features in ``data``.

    Raises
    ------
    NotImplementedError
        When a root-to-leaf path splits on more than 255 distinct features.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ np.arange(8, dtype=np.float32)
    >>> model = mojolearn.RandomForestRegressor().fit(X, y)
    >>> explainer = mojolearn.TreeExplainer(model, X[:200])
    >>> explainer.shap_values(X[:10]).shape
    (10, 8)
    >>> explainer.shap_interaction_values(X[:10]).shape
    (10, 8, 8)
    """

    _mojolearn_native_public = True
    # check's other side: the same explainer on the other device (`_explainer_device_twin` above)
    _mojolearn_device = True
    _mojolearn_device_state = None
    _mojolearn_device_twin = _explainer_device_twin

    def __init__(self, model, data=None, model_output="raw", feature_perturbation="tree_path_dependent",
                 feature_names=None, approximate=False, link=None, linearize_link=None, *, numeric_mode=None,
                 device=None):
        return _TREES(self, _OP.trees_explainer_init,
                      (model, data, feature_perturbation, model_output, numeric_mode, device, feature_names,
                       approximate, link, linearize_link), _TREES_CONTEXT)

    def close(self):
        """Release the explainer's native resources.

        After ``close``, ``shap_values`` and ``shap_interaction_values`` raise
        ``RuntimeError``.
        """
        return _TREES(self, _OP.trees_explainer_close, (), _TREES_CONTEXT)

    def shap_values(self, X, y=None, tree_limit=None, approximate=False, check_additivity=True):
        """SHAP values of the rows of ``X``.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Rows to explain, converted to float32. A feature count different from
            ``data`` raises ``ValueError``.
        y : None, default None
            Must be None (``shap`` reads it to explain a loss, which is not
            available).
        tree_limit : None or -1, default None
            Every tree is explained; other values raise ``NotImplementedError``.
        approximate : bool, default False
            Must be False (Saabas' approximation is not available).
        check_additivity : bool, default True
            Accepted; the exact values add up to the model output by
            construction, so no separate check runs.

        Returns
        -------
        array, float32
            Shape (n_samples, n_features) for one output, else
            (n_samples, n_features, n_outputs).
        """
        return _TREES(self, _OP.trees_explainer_values, (X, y, tree_limit, approximate, check_additivity),
                      _TREES_CONTEXT)

    def shap_interaction_values(self, X, y=None, tree_limit=None):
        """SHAP interaction values of the rows of ``X``.

        The ``shap`` package's path-dependent interaction values: entry
        ``[r, i, j]`` (``i != j``) is half the interaction effect of features
        ``i`` and ``j`` on row ``r``, entry ``[r, i, i]`` is the main effect of
        feature ``i``, each matrix is symmetric up to float32 rounding, and each
        of its rows sums to that feature's SHAP value (``shap_values``), so a
        whole matrix sums to the model output minus ``expected_value``.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Rows to explain, converted to float32. A feature count different
            from ``data`` raises ``ValueError``.
        y : None, default None
            Must be None, as in ``shap_values``.
        tree_limit : None or -1, default None
            Every tree is explained; other values raise ``NotImplementedError``.

        Returns
        -------
        array, float32
            Shape (n_samples, n_features, n_features) for one output, else
            (n_samples, n_features, n_features, n_outputs).

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> rng = np.random.default_rng(0)
        >>> X = rng.random((500, 4), dtype=np.float32)
        >>> y = X[:, 0] * X[:, 1]
        >>> model = mojolearn.RandomForestRegressor(n_estimators=10).fit(X, y)
        >>> phi = mojolearn.TreeExplainer(model, X[:100]).shap_interaction_values(X[:5])
        >>> phi.shape
        (5, 4, 4)
        """
        return _TREES(self, _OP.trees_explainer_interactions, (X, y, tree_limit), _TREES_CONTEXT)


# KernelExplainer / PermutationExplainer: every operation is one call into the
# native owner (bindings/trees_agnostic_native_door.mojo). It admits the model
# through its compiled model-selection plan, evaluates it there (never its
# Python predict) and drives the xtrees agnostic kernels and chunk loops.
class KernelExplainer(_TreesEnsembleBase):
    """Model-agnostic Kernel SHAP values.

    Follows the ``shap`` package's ``KernelExplainer``: every coalition size
    small enough is enumerated in full, the rest are sampled with Kernel SHAP
    weights, and the values come from the efficiency-constrained weighted
    least squares. Every step runs on the device on GPU installs. The model is called on synthetic rows built from ``data``, so
    explaining ``n`` rows makes ``n * n_coalitions * n_background`` model
    evaluations.

    Differs from ``shap``: random draws come from mojolearn's own seeded
    generator, so values differ from ``shap``'s for the same seed; sampled
    coalitions come in complementary pairs and are not de-duplicated (as in
    cuML); there is no l1 feature selection; every feature is treated as
    varying.

    Parameters
    ----------
    model : estimator
        A fitted mojolearn estimator. For a classifier with
        ``predict_proba`` the probabilities are explained, otherwise
        ``predict``. Any other model, including a Python function, raises
        ``TypeError``.
    data : array of shape (n_background, n_features)
        Background rows that stand in for missing features.
    link : {"identity", "logit"}, default "identity"
        Applied to the model output before it is explained, by name; a link
        object or any other name raises ``NotImplementedError``.
    random_state : int or None, default None
        Seed for the coalition sampling: None (seed 0) or a nonnegative int.
        Anything else, including a ``RandomState`` object, raises
        ``ValueError``.
    device : {None, "gpu", "cpu"}, default None
        Where the explanation runs. None uses this installation's device,
        ``"cpu"`` runs on the CPU and ``"gpu"`` requires a GPU installation.
        An explicit value must name the side ``model`` runs on (a model
        constructed with ``device=None`` runs on this installation's device);
        any other value raises ``ValueError``.

    Attributes
    ----------
    expected_value : float or array of shape (n_outputs,)
        The mean model output over ``data``, through ``link``: a float for one
        output, else a float64 array.
    n_outputs_ : int
        Number of model outputs explained.
    n_features_in_ : int
        Number of features in ``data``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ np.arange(8, dtype=np.float32)
    >>> model = mojolearn.RandomForestRegressor().fit(X, y)
    >>> explainer = mojolearn.KernelExplainer(model, X[:50], random_state=0)
    >>> explainer.shap_values(X[:10]).shape
    (10, 8)
    """

    _mojolearn_native_public = True
    # check's other side: the same explainer on the other device (`_explainer_device_twin` above)
    _mojolearn_device = True
    _mojolearn_device_state = None
    _mojolearn_device_twin = _explainer_device_twin

    def __init__(self, model, data, *, link="identity", random_state=None, numeric_mode=None, device=None):
        return _TREES(self, _OP.trees_agnostic_kernel_init,
                      (model, data, random_state, link, numeric_mode, device), _TREES_CONTEXT)

    def shap_values(self, X, nsamples="auto", l1_reg="auto"):
        """Kernel SHAP values of the rows of ``X``.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Rows to explain, converted to float32. A feature count different from
            ``data`` raises ``ValueError``.
        nsamples : int or "auto", default "auto"
            Number of coalitions per row. ``"auto"`` is ``2 * n_features + 2048``.
            With 30 features or fewer it is capped at ``2**n_features - 2``.
        l1_reg : {"auto", False, 0}, default "auto"
            Accepted for compatibility; no l1 feature selection is done, and any
            other value raises ``NotImplementedError``.

        Returns
        -------
        array, float64
            Shape (n_samples, n_features) for one output, else
            (n_samples, n_features, n_outputs).
        """
        return _TREES(self, _OP.trees_agnostic_kernel_values, (X, nsamples, l1_reg), _TREES_CONTEXT)


class PermutationExplainer(_TreesEnsembleBase):
    """Model-agnostic Permutation SHAP values.

    Follows the ``shap`` package's ``PermutationExplainer``: each random
    permutation of the features adds them one by one (forward), then removes
    them (backward), and each feature's marginal contribution is averaged over
    the background rows and the permutations. Every step runs on the device on
    GPU installs.

    Differs from ``shap``: random permutations come from mojolearn's own
    seeded generator, so values differ from ``shap``'s for the same seed.

    Parameters
    ----------
    model : estimator
        A fitted mojolearn estimator. For a classifier with
        ``predict_proba`` the probabilities are explained, otherwise
        ``predict``. Any other model, including a Python function, raises
        ``TypeError``.
    data : array of shape (n_background, n_features)
        Background rows that stand in for missing features.
    random_state : int or None, default None
        Seed for the permutations: None (seed 0) or a nonnegative int.
        Anything else, including a ``RandomState`` object, raises
        ``ValueError``.
    device : {None, "gpu", "cpu"}, default None
        Where the explanation runs. None uses this installation's device,
        ``"cpu"`` runs on the CPU and ``"gpu"`` requires a GPU installation.
        An explicit value must name the side ``model`` runs on (a model
        constructed with ``device=None`` runs on this installation's device);
        any other value raises ``ValueError``.

    Attributes
    ----------
    expected_value : float or array of shape (n_outputs,)
        The mean model output over ``data``: a float for one output, else a
        float64 array.
    n_outputs_ : int
        Number of model outputs explained.
    n_features_in_ : int
        Number of features in ``data``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ np.arange(8, dtype=np.float32)
    >>> model = mojolearn.Ridge().fit(X, y)
    >>> explainer = mojolearn.PermutationExplainer(model, X[:50], random_state=0)
    >>> explainer.shap_values(X[:10], npermutations=5).shape
    (10, 8)
    """

    _mojolearn_native_public = True
    # check's other side: the same explainer on the other device (`_explainer_device_twin` above)
    _mojolearn_device = True
    _mojolearn_device_state = None
    _mojolearn_device_twin = _explainer_device_twin

    def __init__(self, model, data, *, random_state=None, numeric_mode=None, device=None):
        return _TREES(self, _OP.trees_agnostic_permutation_init,
                      (model, data, random_state, None, numeric_mode, device), _TREES_CONTEXT)

    def shap_values(self, X, npermutations=10):
        """Permutation SHAP values of the rows of ``X``.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Rows to explain, converted to float32. A feature count different from
            ``data`` raises ``ValueError``.
        npermutations : int, default 10
            Number of random feature permutations per row; less than 1 raises
            ``ValueError``.

        Returns
        -------
        array, float64
            Shape (n_samples, n_features) for one output, else
            (n_samples, n_features, n_outputs).
        """
        return _TREES(self, _OP.trees_agnostic_permutation_values, (X, npermutations), _TREES_CONTEXT)


def _connect_explainers():
    # glue: install the native attribute descriptor once at class definition;
    # the inherited Python output getter must not surround public operations.
    if "trees_unavailable" in _TREES_CONTEXT:
        return
    from types import BuiltinFunctionType, MethodType
    from ._native_host_owner import _binding
    from ._native_classical_bridge import _layout
    module = _binding()._module
    attribute = module.standard_scaler_attribute_call
    factory = module.classical_attribute_descriptor
    if type(attribute) is not BuiltinFunctionType or type(factory) is not BuiltinFunctionType:
        raise TypeError("native explainers require compiled attribute entries")
    descriptor = factory(MethodType(attribute, _TREES_CONTEXT))
    layouts = _TREES_CONTEXT.setdefault("classical_public_layouts", {})
    for cls in (TreeExplainer, KernelExplainer, PermutationExplainer):  # glue: the three explainer classes, once at import
        cls.__getattribute__ = descriptor
        layouts[cls] = _layout(cls, descriptor)
    _TREES_CONTEXT["classical_public_installed"] = True
    _TREES_CONTEXT["classical_attribute_descriptor"] = descriptor


_connect_explainers()


# glue: once at import. The trees door holds these classes' public names and
# runs the family's class connections; imported first, this module imports
# it, and it imports every tree algorithm module (this one included).
# glue: set_params rebuilds these through their native constructors with no
# Python __init__ frame (bindings/mojolearn/_mode.py `_connect_native_init`);
# each argument tuple mirrors the __init__ body of its class above.
from ._mode import _connect_native_init  # noqa: E402
_connect_native_init(TreeExplainer, _TREES, _OP.trees_explainer_init,
                     ("model", "data", "feature_perturbation", "model_output", "numeric_mode", "device",
                      "feature_names", "approximate", "link", "linearize_link"), _TREES_CONTEXT)
_connect_native_init(KernelExplainer, _TREES, _OP.trees_agnostic_kernel_init,
                     ("model", "data", "random_state", "link", "numeric_mode", "device"), _TREES_CONTEXT)
_connect_native_init(PermutationExplainer, _TREES, _OP.trees_agnostic_permutation_init,
                     ("model", "data", "random_state", None, "numeric_mode", "device"), _TREES_CONTEXT)
from . import _expansion_trees  # noqa: E402,F401
