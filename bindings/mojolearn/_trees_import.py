# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ImportedTreeModel (lane gbdt-import-1, 2026-11-29;
bindings/trees_import_door.mojo).

Every public method is one call into the tree-ensemble owner (operations
`trees_import_*`). The model text is parsed in Mojo (xtrees/tree_import.mojo)
and predicted by the x_trees kernels (xtrees/tree_import_device.mojo on GPU
installs, xtrees/tree_import_host.mojo on the CPU); nothing of XGBoost or
LightGBM is imported. The name is lazy (`mojolearn.__init__._LAZY_NAMES`), so
no other tree class's import loads this module.
"""
from ._trees_common import _TREES, _TREES_CONTEXT, _OP, _TreesEnsembleBase

__all__ = ["ImportedTreeModel"]

_NAN = float("nan")


class ImportedTreeModel(_TreesEnsembleBase):
    """A tree ensemble trained by XGBoost or LightGBM, predicted by mojolearn.

    Reads an XGBoost JSON model (``Booster.save_model("model.json")``; gbtree
    and dart boosters) or a LightGBM text model (``Booster.save_model`` or
    ``model_to_string``) without importing either library, and predicts it on
    the GPU on GPU installs and on the CPU otherwise. In ``identical`` mode
    the predictions are the same bits on every device.

    Splits follow the source library exactly on float32 inputs: XGBoost's
    ``x < threshold`` with its default directions for missing values and its
    categorical sets, LightGBM's ``x <= threshold`` with its missing types
    (none, zero, NaN), default directions and categorical bitsets. Numbers in
    the model text are read with correct rounding, so every threshold and leaf
    value is the source's own.

    Margins, per format:

    - XGBoost (gbtree): the same float32 sum XGBoost's CPU predictor computes,
      base margin first and then each tree's leaf in model order, so the
      margin is bit for bit XGBoost's, except that a partial sum below
      ``2**-126`` is flushed to zero, and that for a logistic or log-link
      objective whose ``base_score`` is not 0.5 or 1 the base margin may
      differ from XGBoost's by one unit in the last place (XGBoost takes the
      logarithm with the platform's C library). In a multi-class model the
      margin of class ``j`` is its base margin followed by exactly the trees
      whose ``tree_info`` is ``j``, in model order; an iteration is
      ``num_class * num_parallel_tree`` trees.
    - XGBoost (dart): the same order, each tree's leaf multiplied by its
      ``weight_drop`` and the rounded product added, as XGBoost's CPU
      predictor does.
    - LightGBM: LightGBM sums its double leaves in double. Here each leaf is a
      pair of float32 values carrying its double to about 48 bits, and the
      pairs are summed in the same order, so the float32 margin is the float32
      nearest to LightGBM's double margin unless that margin lies within about
      ``n_trees * 2**-46`` times the sum of the row's absolute leaf values of a
      float32 rounding boundary, where it is one unit in the last place away
      (so a margin that nearly cancels to zero is not claimed exact).
    - LightGBM linear trees (``linear_tree=True``): a leaf's output is its
      constant plus each coefficient times its feature, carried the same
      way, and the leaf's plain value when one of its features is NaN, as
      LightGBM predicts.

    ``mojolearn.TreeExplainer(model)`` explains an imported model, with the
    node covers stored in the model file when ``data`` is None (not a model
    with linear trees, whose leaves are not single values).

    Parameters
    ----------
    model_file : str, default None
        Path of the saved model.
    model_str : str, default None
        The model's text. Exactly one of ``model_file`` and ``model_str`` is
        given.
    format : {"auto", "xgboost", "lightgbm"}, default "auto"
        The model's format; ``"auto"`` reads a text starting with ``{`` as
        XGBoost JSON and one starting with ``tree`` as LightGBM.
    numeric_mode : {None, "identical", "fast"}, default None
        The numeric mode; None uses the process default.
    device : {None, "gpu", "cpu"}, default None
        Where predictions run. None uses this installation's device, ``"cpu"``
        runs on the CPU and ``"gpu"`` requires a GPU installation.

    Attributes
    ----------
    format_ : str
        ``"xgboost"`` or ``"lightgbm"``.
    objective_ : str
        The model's objective as the source library names it.
    n_features_in_ : int
        Number of features the model reads.
    n_outputs_ : int
        Number of outputs (classes for a multiclass model, else 1).
    n_trees_ : int
        Number of trees.
    n_iterations_ : int
        Number of boosting iterations (trees per iteration: outputs times
        XGBoost's ``num_parallel_tree``).
    feature_names : list of str or None
        The feature names stored in the model file (XGBoost's
        ``Booster.feature_names``; LightGBM stores ``Column_0``, ... when it
        was trained without names), or None when the file stores none.
    classes_ : ndarray of shape (n_classes_,)
        For a classifier objective (XGBoost ``binary:*`` and ``multi:*``,
        LightGBM ``binary``, ``multiclass`` and ``multiclassova``): the
        class labels ``0 .. n_classes_ - 1``, as XGBClassifier and
        LGBMClassifier number them. Not set for other objectives.
    n_classes_ : int
        The number of classes, for a classifier objective only.

    Raises
    ------
    NotImplementedError
        For gblinear boosters, vector-leaf or multi-target XGBoost models and
        objectives without a known output transform.
    ValueError
        For a text that is neither format (UBJSON and binary models are not
        read) or a malformed model.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> text = open("model.json").read()          # doctest: +SKIP
    >>> model = mojolearn.ImportedTreeModel(model_str=text)  # doctest: +SKIP
    >>> model.predict(np.zeros((4, model.n_features_in_), np.float32)).shape  # doctest: +SKIP
    (4,)
    """

    _mojolearn_native_public = True
    _mojolearn_device = True

    def __init__(self, model_file=None, *, model_str=None, format="auto", numeric_mode=None, device=None):
        return _TREES(self, _OP.trees_import_init, (model_file, model_str, format, numeric_mode, device),
                      _TREES_CONTEXT)

    def predict(self, X, *, output_margin=False, pred_leaf=False, iteration_range=None, raw_score=False,
                start_iteration=0, num_iteration=None, missing=_NAN, pred_contribs=False, pred_interactions=False,
                approx_contribs=False, pred_contrib=False, validate_features=True, strict_shape=False,
                training=False):
        """Predict the rows of ``X``.

        Takes XGBoost's ``Booster.predict`` words and LightGBM's
        (``raw_score``, ``start_iteration``, ``num_iteration``,
        ``pred_contrib``) for the same meanings.

        Parameters
        ----------
        X : array of shape (n_samples, n_features_in_)
            Rows to predict, converted to float32. NaN is a missing value.
        output_margin, raw_score : bool, default False
            Return the raw margins (before the objective's transform).
        pred_leaf : bool, default False
            Return, for each row and tree, the index of the leaf the row
            reaches: XGBoost's node id or LightGBM's leaf index.
        iteration_range : tuple (begin, end), default None
            Use the trees of iterations ``begin`` to ``end - 1``; ``(0, 0)``
            uses every iteration.
        start_iteration : int, default 0
            LightGBM's first iteration to use.
        num_iteration : int or None, default None
            LightGBM's number of iterations to use; None or a value <= 0 uses
            every remaining iteration.
        missing : float, default NaN
            For XGBoost models, a value that is treated as missing as well as
            NaN (XGBoost's DMatrix ``missing``). Not allowed for LightGBM
            models.
        pred_contribs : bool, default False
            Return the exact TreeSHAP feature contributions of each row, over
            the node covers the model file stores (as XGBoost's own), in
            XGBoost's layout: ``(n_samples, n_features_in_ + 1)`` for one
            output, ``(n_samples, n_outputs, n_features_in_ + 1)`` for several
            (and always with ``strict_shape``); the last column is the bias
            (the expected margin), and each row sums to the raw margin.
        pred_interactions : bool, default False
            Return the SHAP interaction values,
            ``(n_samples, [n_outputs,] n_features_in_ + 1, n_features_in_ + 1)``;
            the last row and column are the bias, the expected margin in
            their corner, and each row sums to that feature's contribution.
        pred_contrib : bool, default False
            LightGBM's word: the contributions in LightGBM's layout,
            ``(n_samples, n_outputs * (n_features_in_ + 1))``, one block per
            output ending in its bias.
        approx_contribs : bool, default False
            Must be False (the approximate contributions are not available).
            The contributions take every tree, ``X`` with exactly
            ``n_features_in_`` columns and NaN as the missing value: an
            iteration range or a ``missing`` value with them raises
            ``NotImplementedError``. Only one prediction type is allowed per
            call.
        validate_features : bool, default True
            Require ``X`` to have exactly ``n_features_in_`` columns; with
            False, extra trailing columns are ignored.
        strict_shape : bool, default False
            Return a 2-D ``(n_samples, n_outputs)`` array even for one
            output (not with ``pred_leaf``).
        training : bool, default False
            Must be False; True raises ``NotImplementedError``.

        Returns
        -------
        array
            float32 of shape (n_samples,) for one output (and for XGBoost's
            ``multi:softmax``, the class index) or (n_samples, n_outputs);
            int32 of shape (n_samples, n_trees) with ``pred_leaf``; float32
            contributions in the layouts above.
        """
        return _TREES(self, _OP.trees_import_predict,
                      (X, output_margin, pred_leaf, iteration_range, raw_score, start_iteration, num_iteration,
                       missing, pred_contribs, pred_interactions, approx_contribs, pred_contrib, validate_features,
                       strict_shape, training), _TREES_CONTEXT)

    def close(self):
        """Release the model's native resources.

        After ``close``, ``predict`` raises ``RuntimeError``.
        """
        return _TREES(self, _OP.trees_import_close, (), _TREES_CONTEXT)


def _connect_import():
    # glue: install the native attribute descriptor once at class definition
    # (the explainers' connection, bindings/mojolearn/_trees_explainers.py
    # `_connect_explainers`, for this one class).
    if "trees_unavailable" in _TREES_CONTEXT:
        return
    from ._native_classical_bridge import _layout
    # The descriptor the explainers installed (their module is loaded by the
    # trees door before any lazy name resolves); built here only if absent.
    descriptor = _TREES_CONTEXT.get("classical_attribute_descriptor")
    if descriptor is None:
        from types import BuiltinFunctionType, MethodType
        from ._native_host_owner import _binding
        module = _binding()._module
        attribute = module.standard_scaler_attribute_call
        factory = module.classical_attribute_descriptor
        if type(attribute) is not BuiltinFunctionType or type(factory) is not BuiltinFunctionType:
            raise TypeError("ImportedTreeModel requires compiled attribute entries")
        descriptor = factory(MethodType(attribute, _TREES_CONTEXT))
        _TREES_CONTEXT["classical_attribute_descriptor"] = descriptor
    layouts = _TREES_CONTEXT.setdefault("classical_public_layouts", {})
    ImportedTreeModel.__getattribute__ = descriptor
    layouts[ImportedTreeModel] = _layout(ImportedTreeModel, descriptor)
    _TREES_CONTEXT["classical_public_installed"] = True
    # lane shap-interact-1: TreeExplainer's door recognizes the class by identity
    _TREES_CONTEXT["trees_import_class"] = ImportedTreeModel


_connect_import()

# glue: set_params rebuilds the model through its native constructor with no
# Python __init__ frame (bindings/mojolearn/_mode.py `_connect_native_init`); the
# argument tuple mirrors the __init__ body above.
from ._mode import _connect_native_init  # noqa: E402
_connect_native_init(ImportedTreeModel, _TREES, _OP.trees_import_init,
                     ("model_file", "model_str", "format", "numeric_mode", "device"), _TREES_CONTEXT)
