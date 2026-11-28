# SPDX-License-Identifier: Apache-2.0
"""``get_feature_names_out`` of the transformers: the names of the output
columns, scikit-learn's for each class."""
# lane set-output-names-1 (2026-11-28). A transformer class takes its method from
# `names_rule(<kind>, ...)` in its body, so its names RULE is fixed when the class
# is created; `_mode.PublicOutputsMixin.__init_subclass__` then gives it
# `set_output` (a class that defines `get_feature_names_out`). The method is one
# binding call: `feature_names_out_native_call` (bindings/feature_names_pack.mojo,
# registered in the shared host owner `_mojolearn_tokenizer_host`) builds the
# names, checks `input_features` and the fitted state, and returns them.
#
# Nothing here runs on an existing call: a transformer's fit, transform and
# predict never read this module, and the entry is connected at the first
# `get_feature_names_out` call, not at import (importing this module loads no
# binding and no other module of the package).

from types import BuiltinFunctionType

__all__ = []

# The kinds of a names rule; bindings/feature_names_pack.mojo holds the same numbers.
ONE_TO_ONE = 0
PREFIXED = 1
MASKED = 2
ONEHOT = 3
POLYNOMIAL = 4
SPLINE = 5
KBINS = 6
KEEP_INDICATOR = 7
TARGET = 8
VOTING = 9
STACKING = 10
TREES_EMBEDDING = 11

#: PREFIXED axis: one output column; the attribute only marks the fit.
AXIS_ONE = -2

_PARAMETERS = """
        Parameters
        ----------
        input_features : array-like of str or None, default None
            Input feature names. None uses ``feature_names_in_`` when ``fit``
            saw a table with string column names, else ``x0``, ``x1``, ...
            When ``fit`` saw names, the given ones must equal them; their
            number must equal ``n_features_in_`` (``ValueError`` otherwise).

        Returns
        -------
        feature_names_out : ndarray of str objects
            The names of the output columns (a list of str when NumPy is not
            installed).

        Raises
        ------
        NotFittedError
            If the transformer is not fitted.
"""

_SUMMARY = {
    ONE_TO_ONE: "Output feature names: the input feature names, one per column.",
    PREFIXED: "Output feature names: the class name in lower case followed by the column number, "
              "for example ``pca0``, ``pca1``, ...",
    MASKED: "Output feature names: the names of the selected input features.",
    ONEHOT: "Output feature names: ``<feature>_<category>`` for each output column, with "
            "``<feature>_infrequent_sklearn`` for a column of grouped infrequent categories.",
    POLYNOMIAL: "Output feature names: each output column's product of input features, for example "
                "``1``, ``x0``, ``x0^2``, ``x0 x1``.",
    SPLINE: "Output feature names: ``<feature>_sp_<j>`` for the j-th spline of each feature.",
    KBINS: "Output feature names: the input feature names with ``encode='ordinal'``, else "
           "``<feature>_<bin>`` for each one-hot column (``x0_0.0``, ``x0_1.0``, ...).",
    KEEP_INDICATOR: "Output feature names: the kept input feature names, then "
                    "``missingindicator_<feature>`` for each missing-indicator column.",
    TARGET: "Output feature names: the input feature names, or ``<feature>_<class>`` for each class "
            "of a multiclass target.",
    VOTING: "Output feature names: ``<class name>_<estimator name>`` for each estimator, or "
            "``<class name>_<estimator name><k>`` for each class with ``voting='soft'``.",
    STACKING: "Output feature names: ``<class name>_<estimator name>`` for each estimator's output "
              "column (numbered when it has several), then the input feature names with "
              "``passthrough=True``.",
    TREES_EMBEDDING: "Output feature names: ``randomtreesembedding_<tree>_<leaf>`` for each leaf of "
                     "each tree.",
}

#: The compiled entry and the classical context, connected by the first call.
_CONNECTION = []


def _connect():
    # glue: once, at the first get_feature_names_out call of the process
    from ._native_host_owner import _binding
    from ._classical_owner import _CLASSICAL
    entry = _binding()._module.feature_names_out_native_call
    if type(entry) is not BuiltinFunctionType:
        raise TypeError("get_feature_names_out requires its compiled entry")
    _CONNECTION.extend((entry, _CLASSICAL))
    return _CONNECTION


def names_rule(kind, attribute=None, axis=0):
    """The ``get_feature_names_out`` of a class whose names follow `kind`
    (fitted `attribute` and `axis` as the kind reads them); called once per
    class, in its body."""
    rule = (kind, attribute, axis)

    def get_feature_names_out(self, input_features=None):
        connection = _CONNECTION or _connect()
        return connection[0](self, rule, input_features, connection[1])

    get_feature_names_out.__doc__ = _SUMMARY[kind] + "\n" + _PARAMETERS
    return get_feature_names_out
