# SPDX-License-Identifier: Apache-2.0
"""Import-time schemas for native parameter reads and nested built-in values."""
from types import BuiltinFunctionType, ModuleType


def connect():
    from ._native_host_owner import _binding
    entry = _binding()._module.params_metadata_native_call
    if type(entry) is not BuiltinFunctionType:
        raise TypeError('parameter metadata requires a compiled native entry')
    return entry, dict(plans={}, missing=object(), pending={}, ready=False)


def _resolver(context):
    def resolved(cls, name):
        # glue: inspect native class namespaces without descriptor invocation
        return next((vars(base)[name] for base in type.__dict__['__mro__'].__get__(cls)  # glue: import-time namespace metadata, no runtime descriptor call
                     if name in vars(base)), context['missing'])
    return resolved


# The fixed built-in getter identities and their schema kinds, by the module
# that defines them: (module, class, kind, recurse). A module's getters join
# the schema table when its family loads (lane lazy-family-import, 2026-11-12);
# a class's getter comes from its own ancestry, so its module is loaded then.
_SCHEMA_SOURCES = (
    ('_mode', 'ParamsMixin', 'signature', True),
    ('_decomp_common', '_Base', 'declared', False),
    ('_prep_common', '_PrepBase', 'declared', False),
    ('preprocessing', '_ScalerProtocol', 'declared', False),
    ('preprocessing', 'StandardScaler', 'native_declared', False),
    ('preprocessing', 'MinMaxScaler', 'native_declared', False),
    ('_prep_robust', 'RobustScaler', 'native_declared', False),
    ('_prep_maxabs', 'MaxAbsScaler', 'native_declared', False),
    ('_prep_classify', 'LinearDiscriminantAnalysis', 'native_declared', False),
    ('linear_model', 'LinearRegression', 'signature', False),
    ('linear_model', 'Ridge', 'signature', False),
    ('linear_model', 'LogisticRegression', 'signature', False),
    ('_forest_protocol', 'ForestProtocol', 'forest', False),
    ('_gbdt_adapters', '_GBDTAdapter', 'gbdt', False),
    ('model_selection', '_Splitter', 'splitter', False),
    ('model_selection', '_Repeated', 'repeated', False),
    ('model_selection', '_BaseSearch', 'search', False),
    ('_training_impl', '_Optimizer', 'optimizer', False),
    # The 2026-12-01 families whose own door answers get_params from a fixed name tuple equal to their constructor's
    # parameters (_PARAMS / _PARAM_NAMES): their schema is the constructor signature, so a nested read (a search or a
    # pipeline holding one) has a plan and the class is not left 'unconnected' (lane tfix2-misc, 2026-12-05;
    # test_native_params_metadata::test_all_public_generic_getters_have_connected_schemas). Import-time only.
    ('_survx_rsf', 'RandomSurvivalForest', 'signature', False),
    ('_seqmc_hmm', '_BaseHMM', 'signature', False),
    ('_seqmc_pf', '_Model', 'signature', False),
    ('_seqmc_pf', 'ParticleFilter', 'signature', False),
)


def _schemas(schemas=None):
    # glue: the fixed built-in getter identities of the loaded modules, added
    # to `schemas` in place (a getter already present keeps its kind)
    import sys
    schemas = {} if schemas is None else schemas
    for module_name, class_name, kind, recurse in _SCHEMA_SOURCES:  # glue: fixed schema table
        module = sys.modules.get(__package__ + '.' + module_name)
        if module is not None:
            schemas.setdefault(getattr(module, class_name).get_params, (kind, recurse))
    return schemas


def connect_classes(context, package):
    # glue: fixed schemas are connected after all built-in class installers
    import sys
    schemas = context['schemas'] = _schemas(context.get('schemas'))
    classes = set()
    for name, module in tuple(sys.modules.items()):  # glue: loaded built-in class identities only
        if (name == package.__name__ or name.startswith(package.__name__ + '.')) and not name.startswith(package.__name__ + '.tests'):
            if type(module) is ModuleType:
                # Raw declared metadata skips extension types without a module
                # and never invokes a descriptor or string-subclass protocol.
                classes.update(value for value in vars(module).values()  # glue: fixed product class declarations; imported external/test callbacks are not built-in debt
                               if type(value) is type
                               and type(owner := vars(value).get('__module__')) is str
                               and (owner == package.__name__ or owner.startswith(package.__name__ + '.'))
                               and not owner.startswith(package.__name__ + '.tests'))
    for cls in classes:  # glue: native parameter schemas, never product-time introspection
        if cls in context['plans'] or cls in context['pending']:
            continue  # Never bless changes to a previously pinned class.
        getter = _resolver(context)(cls, 'get_params')
        if getter is context['missing']:
            continue
        if getter not in schemas:
            context['pending'][cls] = 'unconnected built-in parameter getter'
            continue
        try:
            context['plans'][cls] = _schema_plan(context, cls, *schemas[getter])
        except (TypeError, ValueError, KeyError) as error:
            context['pending'][cls] = 'native parameter schema is incomplete: ' + str(error)
    context['ready'] = True


def _schema_plan(context, cls, kind, recurse):
    # glue: one class's fixed parameter schema, built when the class is connected
    import inspect
    import sys
    from . import _mode
    resolved = _resolver(context)
    initializer = resolved(cls, '__init__')
    if recurse and resolved(cls, '_get_param_names') is not resolved(_mode.ParamsMixin, '_get_param_names'):
        raise TypeError('custom Python parameter-name callbacks are not supported by the native schema')
    if kind in ('declared', 'native_declared'):
        names = tuple(resolved(cls, '_parameters'))
    elif kind == 'forest':
        names = tuple(resolved(cls, '_parameter_names'))
    elif kind == 'search':
        model_selection = sys.modules[__package__ + '.model_selection']
        names = model_selection._NATIVE_CONTEXT['family_msel_search_layouts'][cls]['parameters']
    elif kind in ('splitter', 'repeated'):
        names = ()
    elif kind == 'optimizer':
        _training_impl = sys.modules[__package__ + '._training_impl']
        names = (('accumulation_steps', 'dampening', 'lr', 'lr_schedule', 'maximize', 'momentum',
                  'nesterov', 'numeric_mode', 'params', 'resident', 'weight_decay')
                 if issubclass(cls, _training_impl.SGD) else
                 ('accumulation_steps', 'betas', 'eps', 'lr', 'lr_schedule', 'maximize',
                  'numeric_mode', 'params', 'resident', 'weight_decay'))
    else:
        parameters = inspect.signature(initializer).parameters.values()
        names = tuple(p.name for p in parameters if p.name != 'self'  # glue: constructor signature metadata
                      and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD))
        if kind == 'signature':
            if initializer is not object.__init__ and issubclass(cls, _mode.NumericModeMixin) and 'numeric_mode' not in names:
                names += ('numeric_mode',)
            names = tuple(sorted(names))  # glue: fixed import-time constructor-name order, never a product-time reduction
    if any(type(name) is not str for name in names):  # glue: native schema field identities
        raise TypeError('parameter names must be exact strings')
    protected = ('__init__', '_get_param_names', 'get_params', '__getattribute__', '__getattr__',
                 '_parameters', '_parameter_names')
    pinned = tuple((name, resolved(cls, name)) for name in protected + names)  # glue: freeze parameter descriptors and method identities
    return dict(kind=kind, recurse=recurse, names=names, pinned=pinned,
                class_name=cls.__name__,
                fields_only=kind in ('native_declared', 'forest', 'search', 'optimizer') or (kind == 'signature' and not recurse),
                missing_error=('KeyError' if kind in ('native_declared', 'search', 'optimizer') else
                               'TypeError' if kind == 'signature' else 'AttributeError'),
                gbdt_init=sys.modules[__package__ + '._gbdt_adapters']._GBDTAdapter.__init__ if kind == 'gbdt' else None)


def connect_subclass(context, cls):
    # glue: an application subclass of a connected estimator gets its own
    # schema when its class statement runs, from its own constructor
    # signature (scikit-learn's get_params contract). The inherited plan pins
    # the base's __init__ and class fields, so a subclass with its own
    # __init__ or a class-level default (numeric_mode = 'identical') was
    # refused as "changed after connection". Every other protected hook must
    # still be the connected base's; otherwise the inherited plan stays and
    # keeps refusing.
    if not context['ready'] or type(cls) is not type:
        return
    base = next((context['plans'][ancestor] for ancestor in type.__dict__['__mro__'].__get__(cls)[1:]  # glue: ancestry read once at class definition
                 if ancestor in context['plans']), None)
    if base is None:
        return
    resolved = _resolver(context)
    getter = resolved(cls, 'get_params')
    kind_recurse = context['schemas'].get(getter)
    if kind_recurse is None or kind_recurse[0] != base['kind']:
        return
    pinned = dict(base['pinned'])  # glue: the base's frozen hook identities
    for name in ('_get_param_names', 'get_params', '__getattribute__', '__getattr__', '_parameters', '_parameter_names'):  # glue: fixed hook names
        if resolved(cls, name) is not pinned[name]:
            return
    try:
        plan = _schema_plan(context, cls, *kind_recurse)
    except (TypeError, ValueError, KeyError):
        return
    context['plans'][cls] = plan
