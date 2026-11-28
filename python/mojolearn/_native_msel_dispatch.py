# SPDX-License-Identifier: Apache-2.0
"""Import-time estimator ABI metadata for compiled cross-validation."""
from types import BuiltinFunctionType, GetSetDescriptorType


def connect(context, package):
    # Called after package classes are defined; nothing here runs in CV.
    # Re-run when a family loads (lane lazy-family-import, 2026-11-12): each
    # block registers the classes of a LOADED family once; a class already in
    # the registry keeps the plan taken when its family first connected.
    import sys
    from . import _backend
    from . import _arena_io
    from _json import encode_basestring_ascii

    def loaded(name):
        return sys.modules.get(package.__name__ + '.' + name)

    linear_model, decomposition = loaded('linear_model'), loaded('decomposition')
    preprocessing, maxabs, robust = loaded('preprocessing'), loaded('_prep_maxabs'), loaded('_prep_robust')
    resample = loaded('resample')
    _backend.default_mode()  # glue: settle the shared default before native metadata reads
    # The CV's FAST define masks (bindings/msel_cv_door.mojo:232 reads the
    # current mode's entry). `identical` is 0 by definition (resample._fast_defines);
    # the `fast` mask needs the resample binding, so it is read when resample is
    # loaded, or now when the process runs FAST. Before that it is 0, and it is
    # rewritten when resample loads (lane lazy-import-fix: the key used to be
    # written only when resample was already imported).
    masks = context.get('family_msel_fast_masks')
    if masks is None or (resample is not None and not context.get('family_msel_fast_masks_read')):
        if resample is None and _backend.default_mode() == "fast":
            import importlib
            resample = importlib.import_module(package.__name__ + '.resample')
        fresh = {"identical": 0, "fast": resample._fast_defines("fast") if resample is not None else 0}
        if masks is None:
            context["family_msel_fast_masks"] = fresh
        else:
            masks.update(fresh)  # glue: two fixed mode entries
        context["family_msel_fast_masks_read"] = resample is not None
    context.update(family_msel_rows_entry=_arena_io._ROWS_CALL,
                   family_msel_rows_context=_arena_io._ROWS_CONTEXT,
                   family_msel_json_string=encode_basestring_ascii)
    registry = context.setdefault('family_msel_estimators', {})
    protected = ('__new__', '__init__', '__getattribute__', '__getattr__', '__setattr__', '__del__',
                 '__hash__', '__eq__', '__ne__',
                 '__sklearn_clone__', 'get_params', 'set_params', 'fit', 'predict', 'predict_proba',
                 'decision_function', 'transform', 'score', 'split', 'get_n_splits', '_parameter_names',
                 '_has_constructor_parameters', '_BINDING', '_mojolearn_device_rows', '_estimator_type')
    class_fields = ('classes_', 'coef_', 'feature_importances_', '_power', '_loss_name', '_nodes', '_hyper', '_replace')

    def register(cls, entry, owner_context, parameters, init, methods, forest=None):
        # glue: fixed class layout, parameter names and native method ABIs.
        # True when newly registered; an already connected class is kept.
        if cls in registry:
            return False
        mro = type.__dict__['__mro__'].__get__(cls)
        fields = tuple(type.__dict__['__dict__'].__get__(base) for base in mro)  # glue: import-time class metadata
        descriptor = next((row['__dict__'] for row in fields if '__dict__' in row), None)  # glue: native storage layout
        if type(cls) is not type or type(descriptor) is not GetSetDescriptorType:
            raise TypeError('native CV requires an ordinary native instance dictionary')
        hooks = tuple((base, name, row.get(name)) for base, row in zip(mro, fields)  # glue: retain method/layout identities once
                      for name in protected + class_fields)  # glue: fixed import-time method identity inventory
        # The member's own device travels with it (device wave): a class that
        # takes `device=` (it declares `_mojolearn_device`, the pilot's
        # marker) has `device` as its LAST constructor parameter, so every
        # clone, candidate and worker copy built from this schema carries the
        # member's device unchanged. A recipe that already names it is kept;
        # a class without the marker has no such parameter and its members
        # read as device=None (bindings/msel_member_device_unpack.mojo).
        parameters = tuple(parameters)
        if getattr(cls, '_mojolearn_device', False) and 'device' not in parameters:
            parameters += ('device',)
        registry[cls] = dict(entry=entry if type(entry) is BuiltinFunctionType else None,
                             context=owner_context, parameters=tuple(parameters), init=init,
                             methods=methods, forest=forest, mro=mro, hooks=hooks,
                             fields_get=descriptor.__get__, protected=protected, classifier=getattr(cls, '_estimator_type', None) == 'classifier',
                             estimator_type=getattr(cls, '_estimator_type', None),
                             device_rows=bool(getattr(cls, '_mojolearn_device_rows', False)),
                             # The class's OWN member mark (core/member_abi.mojo), never an
                             # inherited one: a subclass publishes for itself or keeps its doors.
                             member=fields[0].get('_mojolearn_member'))
        return True

    # Each recipe contains argument positions or fixed values. Native code
    # builds the ABI tuple; it never calls a Python method/constructor.
    arg = lambda at: ('arg', at)
    const = lambda value: ('constant', value)
    for cls, names, fit in (() if linear_model is None else (  # glue: two native linear schemas
            (linear_model.LinearRegression, ('fit_intercept', 'numeric_mode', 'device'), 'ols_fit'),
            (linear_model.Ridge, ('alpha', 'solver', 'fit_intercept', 'normalize', 'numeric_mode', 'device'), 'ridge_fit'))):
        register(cls, linear_model._native_classical, linear_model._CLASSICAL, names, 'initialize', {
            'fit': (fit, (arg(0), arg(1), const(None))),
            'predict': ('predict_public', (arg(0),)),
            'score': ('score_public', (arg(0), arg(1))),
            'get_params': ('get_params', (const(False),)),
            'set_params': ('set_params', (arg(0),)),
        })
        # The old Python scorer was an internal caller and consumed the
        # float32 kernel output. A native scorer has no Python package frame;
        # select that same output explicitly without changing public predict.
        registry[cls]['scorer_predict_operation'] = 'predict_score'
        if cls is linear_model.Ridge:
            registry[cls]['methods']['validate_params'] = ('validate_params', ())
    if decomposition is not None:
        register(decomposition.PCA, decomposition._PCA_ENTRY, decomposition._PCA_CONTEXT,
                 ('n_components', 'copy', 'whiten', 'svd_solver', 'tol', 'iterated_power', 'n_oversamples',
                  'power_iteration_normalizer', 'random_state', 'numeric_mode', 'device'), 'initialize', {
                     'fit': ('fit', (arg(0), arg(1))), 'transform': ('transform', (arg(0),)),
                     'get_params': ('get_params', (const(False),)),
                     'set_params': ('set_params', (arg(0),)),
                 })
    scalers = ()
    if preprocessing is not None:
        scalers += ((preprocessing.StandardScaler, 'STANDARD', ('copy', 'with_mean', 'with_std', 'numeric_mode', 'device'), (arg(0), const(False), const(None)), preprocessing),
                    (preprocessing.MinMaxScaler, 'MINMAX', ('feature_range', 'copy', 'clip', 'numeric_mode', 'device'), (arg(0), const(False)), preprocessing))
    # MaxAbsScaler and RobustScaler each live in their owner's module (lane py-algo-b, 2026-11-28).
    if maxabs is not None:
        scalers += ((maxabs.MaxAbsScaler, 'MAXABS', ('copy', 'numeric_mode', 'device'), (arg(0),), maxabs),)
    if robust is not None:
        scalers += ((robust.RobustScaler, 'ROBUST', ('with_centering', 'with_scaling', 'quantile_range', 'copy', 'unit_variance', 'numeric_mode', 'device'), (arg(0),), robust),)
    for cls, owner, names, transform, module in scalers:  # glue: fixed native scaler schemas
        register(cls, vars(module)['_' + owner + '_CALL'], vars(module)['_' + owner + '_CONTEXT'], names, 'init', {
            'fit': ('fit', (arg(0), arg(1))), 'transform': ('transform', transform),
            'get_params': ('get_params', (const(False),)),
            'set_params': ('set_params', (arg(0),)),
        })
    if preprocessing is not None:
        registry[preprocessing.StandardScaler]['fit_entry'] = preprocessing._STANDARD_FIT
    forests = tuple(getattr(module, name) for module, names in (  # glue: exact native forest schemas of loaded families
        (loaded('randomforest'), ('RandomForestClassifier', 'RandomForestRegressor')),
        (loaded('extratrees'), ('ExtraTreesClassifier', 'ExtraTreesRegressor')),
        # The trees' defining module, not the `tree` re-export: `mojolearn.DecisionTree*` routes to
        # `_expansion_trees` (_LAZY_NAMES), so gating on `tree` left them unregistered and an
        # ensemble member was refused by Sequential admission (lane lazy-import-fix).
        (loaded('_expansion_trees'), ('DecisionTreeClassifier', 'DecisionTreeRegressor')))
        if module is not None for name in names)
    if any(cls not in registry for cls in forests):
        # A forest class exists only once its module is imported, and each of
        # those modules (randomforest, extratrees, the tree door's parts)
        # imports the trees bridge first: read it from the loaded modules
        # (lane hub-reach-1, 2026-11-28), so this hub connection, which every
        # family's pass runs, names no tree module (tools/lane_select.py).
        _native_trees_bridge = loaded('_native_trees_bridge')
        entry, trees = _native_trees_bridge.connect()
        for cls in forests:  # glue: exact native forest schemas
            if register(cls, entry, trees, getattr(cls, '_parameter_names', ()), None, {
                    'fit': ('trees_forest_fit', (arg(0), arg(1), const(None), const(False), const(None))),
                    'predict': ('trees_forest_predict', (arg(0),)),
                    'predict_proba': ('trees_forest_predict_proba', (arg(0),)),
                    'score': ('trees_score_forest', (arg(0), arg(1), const(None))),
                    }, trees.get('trees_classes', {}).get(cls)) and not registry[cls]['classifier']:
                registry[cls]['methods'].pop('predict_proba')
    # Preserve explicit CPU estimator contexts if the package connected them.
    host = linear_model._CLASSICAL.get('classical_host_context') if linear_model is not None else None
    if host is not None:
        for name, cls in host.get('classical_host_estimators', {}).items():  # glue: already-connected explicit CPU classes
            base = registry[getattr(linear_model, name)]
            register(cls, linear_model._native_classical, host, base['parameters'], base['init'], base['methods'])
            registry[cls]['scorer_predict_operation'] = base['scorer_predict_operation']
    from ._native_msel_extra import connect as connect_extra
    connect_extra(context, register, registry)
    from ._native_msel_prep import connect as connect_prep
    connect_prep(context, register, registry)
    # Marked member classes without a schema of their own, AFTER every hand-written schema above (a class those
    # register was listed as unregistered when this ran first).
    from ._native_msel_more import connect_members
    # The search layouts before the member scan (lane w3f3-b): `_connect_search_members` registers the marked
    # search classes from them, so on a first pass without them GridSearchCV / RandomizedSearchCV stayed waiting
    # (and listed as pending migration) until a later pass.
    # The search classes are model selection's: connected in the first pass
    # after it is imported (it is not the estimator hub; lane py-tables-1).
    if 'family_msel_search_layouts' not in context and loaded('model_selection') is not None:
        from ._native_msel_search import connect as connect_search
        connect_search(context, loaded('model_selection'))
    # The register function is kept for a marked class whose module loads lazily after this connection and
    # registers itself at its own import (_native_msel_more.connect_host_tree_member; lane mf-cal5).
    context['family_msel_register'] = register
    connect_members(context, register, registry)
    neighbors = loaded('neighbors')
    if neighbors is not None:
        registry[neighbors.KNeighborsClassifier]["classes_kind"] = "knn"  # glue: native form of the connected class-label property
    # glue: the DeviceRows door (bindings/device_rows_door.mojo) reads these
    # connected identities from the owner context a door receives; a
    # context without them treats no argument as DeviceRows. A fold's
    # resident store ids for a device kernel entry are read natively from
    # the fold's state (bindings/device_rows_store_door.mojo door_rows_store).
    door = dict(door_rows_class=_arena_io.DeviceRows, door_rows_context=_arena_io._ROWS_CONTEXT)
    for plan in registry.values():  # glue: import-time connection of fixed identities into each owner context
        if type(plan['context']) is dict:
            plan['context'].update(door)
        # A method served by another owner (the x_linear regressors' score through
        # the linear score door, _native_msel_prep) admits the same fold: its
        # context needs the identities too, or a DeviceRows test fold reached
        # Sequential admission and was refused (HuberRegressor cross_val_score).
        for _entry, method_context in plan.get('method_entries', {}).values():  # glue: fixed per-method owners
            if type(method_context) is dict:
                method_context.update(door)
    context.update(family_msel_estimators=registry,
                   family_msel_pending_estimators=tuple(value for value in _public_classes(package, loaded)  # glue: distinguish known migration debt from external callbacks
                                                        if value not in registry),
                   family_msel_backend_fields=vars(_backend))

    # The scorers' metric plans (_native_msel_metric_plans) and the parallel
    # CV metadata serve model selection's scorers and searches only: connected
    # once model selection is imported, never by another family's import
    # (lane py-tables-1). Their readers: bindings/msel_scorer_native_door.mojo,
    # msel_search_state_door.mojo, providers/python/member_ensemble_boundary_door.mojo
    # `_scorer_kwargs` (a `scoring=` value, which only model selection makes),
    # and bindings/parallel_cv_native_door.mojo (parallel_model_selection).
    selection = loaded('model_selection')
    if selection is None:
        return
    if 'family_msel_metric_plans' not in context:
        # model selection's own import names the connector (lane hub-reach-2):
        # this module, which every estimator family's pass runs, imports no
        # metric module; the same function, at the same point of the pass.
        vars(selection)['_connect_msel_scorers'](context, selection)

    from ._native_parallel_cv import connect as connect_parallel
    connect_parallel(context, package)


def _public_classes(package, loaded):
    # glue: the package's public classes whose family is loaded, read from
    # the package namespace or the defining module (never imports a family;
    # lane lazy-family-import binds a public name on its first touch)
    fields = vars(package)
    lazy = fields.get('_LAZY_NAMES', {})
    found = [value for value in fields.values() if type(value) is type]
    for name, where in lazy.items():  # glue: fixed public name table
        if name in fields or where is None:
            continue
        module = loaded(where.lstrip('.'))
        value = vars(module).get(name) if module is not None else None
        if type(value) is type:
            found.append(value)
    return tuple(dict.fromkeys(found))
