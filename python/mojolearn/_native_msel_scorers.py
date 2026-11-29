# SPDX-License-Identifier: Apache-2.0
"""Connect fixed metric/scorer ABIs once, without product Python callbacks."""
from types import BuiltinFunctionType, FunctionType, GetSetDescriptorType, ModuleType

from ._native_msel_metric_plans import METRIC_PLANS


def connect(context, selection):
    from . import _backend, _metrics_impl
    # The connected entries `mojolearn.metrics` does not re-export, named by
    # the modules that define them (the metrics door held exactly these five
    # of METRIC_PLANS), so the release selector charges those modules only.
    from ._metrics_classification import accuracy_fraction, positive_likelihood_ratio, negative_likelihood_ratio
    from ._metrics_regression import regression_error_options, r2_score_options
    expansion = {'accuracy_fraction': accuracy_fraction, 'positive_likelihood_ratio': positive_likelihood_ratio,
                 'negative_likelihood_ratio': negative_likelihood_ratio,
                 'regression_error_options': regression_error_options, 'r2_score_options': r2_score_options}
    metrics = {}
    for name, recipe in METRIC_PLANS.items():  # glue: fixed native metric operation metadata
        # Some fixed public metrics are exported by the expansion module only;
        # the metrics alias does not re-export every connected entry. Read the
        # owned namespace directly without invoking module attribute hooks.
        function = vars(_metrics_impl).get(name)
        if function is None:
            function = expansion.get(name)
        if type(function) is not FunctionType:
            raise TypeError(f'native scorer metric {name} is not the connected public function')
        fields = function.__globals__
        entry = fields['_NATIVE']
        metrics[function] = dict(recipe, name=name, code=function.__code__, entry=entry if type(entry) is BuiltinFunctionType else None,
                                 context=fields['_NATIVE_CONTEXT'])
    bindings = {}
    for mode in ('identical', 'fast'):  # glue: retain existing compiled metric bindings by mode once
        try:
            module = _metrics_impl._get_binding(mode)
            module = _backend.exact_host_module(module)  # import-time: the CPU-only facade resolved to its compiled host module once
            if type(module) is not ModuleType:
                raise TypeError('scorer metrics require a compiled extension module')
            bindings[mode] = module
        except (ImportError, AttributeError, TypeError, RuntimeError, ValueError) as error:
            bindings[mode] = type(error).__name__ + ': ' + str(error)
    # The CPU identical metrics module beside the device one (module, or the
    # refusal text): what a scorer hands the metric of an estimator that says
    # device="cpu" on a GPU installation (bindings/msel_scorer_native_door.mojo).
    from . import _native_family_bridge
    cpu_connections = _native_family_bridge.shared_context().setdefault('family_binding_connections_cpu', {})
    if '_mojolearn_metrics' not in cpu_connections:
        # lane perf-leftovers-1: the CPU image is no longer loaded by `connect_bindings` at import; this table
        # snapshots it, so it is connected now
        _native_family_bridge.connect_all('_mojolearn_metrics')
    context['family_msel_metric_bindings_cpu'] = cpu_connections['_mojolearn_metrics'][0]
    cls = selection._Scorer
    descriptor = vars(cls)['__dict__']
    if type(descriptor) is not GetSetDescriptorType:
        raise TypeError('native scorers require native instance dictionary storage')
    hooks = tuple((name, vars(cls).get(name)) for name in ('__call__', '__new__', '__init__', '__repr__', '_score_func', '_sign', '_kwargs', '_response_method', '_name', '__getattribute__',  # glue: fixed scorer class method/protocol identities
                                                        '__getattr__', '__setattr__', '__del__', '__dict__'))
    context.update(family_msel_metric_plans=metrics, family_msel_metric_bindings=bindings,
                   family_msel_metric_function_type=FunctionType, family_msel_scorer_fields=descriptor.__get__,
                   family_msel_scorer_hooks=hooks,
                   family_msel_binary_proba=frozenset(selection._BINARY_PROBA))
