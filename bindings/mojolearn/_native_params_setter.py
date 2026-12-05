# SPDX-License-Identifier: Apache-2.0
"""Import-time constructor plans for the native linear parameter setter."""
from types import BuiltinFunctionType
from ._native_host_owner import _binding

_ENTRY = _binding()._module.params_setter_native_call
if type(_ENTRY) is not BuiltinFunctionType:
    raise TypeError('parameter setters require a compiled native entry')
_CONTEXT = dict(plans={}, missing=object(), ready=False)
# The compiled device check of the setter (a `device` keyword is checked in
# the shared words before anything changes; the route is dropped at commit).
from ._device_table import connect_context as _connect_device_context
_connect_device_context(_CONTEXT)

# These are the field-only constructors already connected by
# _native_msel_prep. No clone callback or parameter copy runs in set_params.
_CLASSES = (
    'SGDClassifier', 'SGDRegressor', 'PoissonRegressor', 'GammaRegressor',
    'TweedieRegressor', 'HuberRegressor', 'BayesianRidge', 'ARDRegression',
    'Lars', 'LassoLars', 'QuantileRegressor', 'Perceptron',
    'PassiveAggressiveClassifier', 'PassiveAggressiveRegressor',
    'RidgeClassifier', 'RidgeCV', 'LassoCV', 'ElasticNetCV', 'LogisticRegressionCV',
)

# Union of the linear native owner's fitted writes, plus shared fitted-state
# bookkeeping. Do not erase arbitrary user fields, including names ending '_'.
_FITTED_FIELDS = (
    'C_', 'Cs_', 'X_max_', 'X_min_', 'X_thresholds_', '_link', 'active_',
    'alpha_', 'alphas_', 'best_score_', 'classes_', 'coef_', 'cv_results_',
    'fortran_copied_', 'increasing_', 'input_copied_', 'intercept_', 'l1_ratio_',
    'lambda_', 'mse_path_', 'n_features_in_', 'n_iter_', 'offset_', 'outliers_',
    'scale_', 'scores_', 't_', 'y_thresholds_', 'numeric_mode_',
    'feature_names_in_', '_mojolearn_fitted', '_mojolearn_fitting', '_mojolearn_params_reset',
)


class NativeParamsSetter:
    def set_params(self, **params):
        """Set constructor parameters and clear fitted state.

        Parameters
        ----------
        **params : keyword arguments
            Constructor parameters; use ``name__parameter`` for nested values.

        Returns
        -------
        self : object
            This estimator with its updated parameters.
        """
        return _ENTRY(self, params, _CONTEXT)


def connect(context, parameter_metadata):
    # glue: exact built-in constructor and native storage identities at import
    import sys
    from types import ModuleType
    from ._native_classical_bridge import _numpy_free_context
    from ._native_owner_lifetime import connect_owner_context
    # Re-run when a family loads (lane lazy-family-import): the linear plans
    # are added once, when the linear expansion is loaded; the ownership
    # context is connected once.
    ownership = _CONTEXT.get('ownership')
    if ownership is None:
        ownership = _numpy_free_context()
        ownership['native_module_type'] = ModuleType
        connect_owner_context(ownership)
    linear = sys.modules.get(__package__ + '._expansion_linear')
    plans = _CONTEXT['plans']  # filled in place; native callers keep reading this table
    for name in (_CLASSES if linear is not None else ()):  # glue: fixed native field-assignment constructor schemas
        cls = vars(linear)[name]
        if cls in plans:
            continue
        plan = context['family_msel_estimators'][cls]
        if plan['init'] is not None or plan['forest'] is not None or plan.get('initial_fields'):
            raise TypeError('linear parameter setter requires its field-only native constructor plan')
        plans[cls] = dict(constructor=plan, class_name=name, fitted_fields=_FITTED_FIELDS)
    # Existing CV configurations can be replaced without executing their
    # constructors or lifecycle hooks. This does not add a splitter setter.
    # The splitters are model selection's: none before it is imported (the
    # estimator hub no longer imports it, lane py-tables-1); the pass after
    # its import connects them (this table is rebuilt on every pass).
    splitters = {cls: context['family_msel_estimators'][cls]
                 for cls in context.get('family_msel_splitter_layouts', ())}  # glue: fixed import-time native splitter connections
    _CONTEXT.update(plans=plans, parameter_metadata=parameter_metadata,
                    ownership=ownership, splitter_plans=splitters, ready=True)
