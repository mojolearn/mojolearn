# SPDX-License-Identifier: Apache-2.0
"""Import-time recipes for prediction from every registered host archive.

`host_predict(path, X)` and `host_predict_proba(path, X)` are one native call:
the archive reader rebuilds the saved model and the compiled owner entry its
public method reaches runs from the fixed recipe its family registered
(`bindings/host_archive_predict_native_unpack.mojo`). Nothing here runs from a
public prediction operation.

`connect` builds the family-neutral part once (`_host_common`); each family's
host module then registers the recipes of its own classes (`register`), so a
family's public owners are named only by that family's module (lane
host-glue-split-1, 2026-11-28: one function named every family before)."""

# The saved classes whose public method selected its host binding through
# `_HostBound._bind` (or the GP classifier's own `_bind`), and therefore
# refused a non-identical saved numeric mode before reading X.
_MODE_CHECKED = frozenset((
    'HostGaussianMixture', 'HostGaussianProcessRegressor', 'HostGaussianProcessClassifier',
    'HostDBSCAN', 'HostAgglomerativeClustering', 'HostSpectralClustering',
    'HostKNeighborsClassifier', 'HostKNeighborsRegressor',
))

# Saved classes whose public interface has neither predict nor
# predict_proba: their AttributeError is preserved, never narrowed.
_NO_PREDICTION = ('HostCholesky', 'HostEmbedding', 'HostHDBSCAN', 'HostIVFIndex',
                  'HostKernelDensity', 'HostMinMaxScaler', 'HostNearestNeighbors',
                  'HostNystroem', 'HostPCA', 'HostRBFSampler', 'HostRadiusNeighbors',
                  'HostStandardScaler', 'HostTruncatedSVD', 'HostUMAP')

#: The recipe word for the public method's X argument.
X = ('input', 0)


def constant(value):
    return ('constant', value)


def call(entry, operation, owner, *arguments):
    # glue: arguments are immutable (input-index, constant) recipe words.
    from types import BuiltinFunctionType
    if type(entry) is not BuiltinFunctionType:
        entry = 'ImportError: native host archive prediction owner is unavailable'
    return (entry, operation, owner, arguments)


def connect(context, core):
    # glue: fixed operation metadata; this function never runs from a public
    # prediction operation, and no public method is a runtime callback.
    # `core` is the core host binding (or its recorded refusal text), which
    # the k-NN prediction operations run on.
    from types import BuiltinFunctionType, ModuleType
    archive = context['host_archive_context']
    archive.update(host_archive_predict_records=(),
                   host_archive_predict_modules={},
                   host_archive_predict_module_type=ModuleType,
                   host_archive_predict_entry_type=BuiltinFunctionType,
                   host_archive_predict_knn_binding=core,
                   host_archive_predict_mode_checked=_MODE_CHECKED,
                   host_archive_predict_svc_context=context['host_inference_context'],
                   host_archive_predict_classes=())
    context['host_archive_predict_context'] = archive
    snapshot(context, (core,))


def snapshot(context, modules):
    # glue: imported host modules and their native exports are fixed ABI metadata
    from types import BuiltinFunctionType, ModuleType
    snapshots = context['host_archive_context']['host_archive_predict_modules']
    for module in modules:  # glue: the family's fixed host bindings
        if type(module) is str or module in snapshots:
            continue
        if type(module) is not ModuleType:
            raise TypeError('host archive bindings require exact native modules')
        fields = vars(module)
        if '__getattr__' in fields:
            raise TypeError('host archive bindings cannot retain Python module hooks')
        snapshots[module] = tuple((key, value) for key, value in fields.items()  # glue: retain actual compiled ABI export identities at setup
                                  if type(key) is str and type(value) is BuiltinFunctionType)
    return snapshots


def register(context, classes, recipes, bindings=()):
    # glue: one family's fixed class/operation metadata, entered once at that
    # family's import. `classes` maps each saved class name to its class,
    # `recipes` each of those names to its (predict, predict_proba) recipe
    # pair, and `bindings` lists the host bindings (or their recorded refusal
    # texts) the family's recipes pass as constants.
    import inspect
    archive = context['host_archive_context']
    snapshot(context, bindings)
    covered = set(archive['host_archive_predict_classes'])
    records = []
    for name, cls in classes.items():  # glue: each fixed native class is recorded only once
        if cls in covered:
            continue
        covered.add(cls)
        if cls.__name__ != name or name not in recipes:
            raise TypeError('saved host prediction requires an explicit native schema for ' + cls.__name__)
        methods = tuple(inspect.getattr_static(cls, method, None)  # glue: retain descriptors as metadata without invoking them
                        for method in ('predict', 'predict_proba'))  # glue: fixed pair of method descriptors retained only at setup
        for descriptor, recipe in zip(methods, recipes[name]):  # glue: missing methods remain missing rather than narrowing available ones
            if (descriptor is None) != (recipe is None):
                raise TypeError('saved host prediction schema does not match ' + name)
        records.append((cls, cls.__mro__, name, methods, recipes[name]))
    archive.update(host_archive_predict_records=archive['host_archive_predict_records'] + tuple(records),
                   host_archive_predict_classes=tuple(covered))


def connect_host_routes(context, rows):
    # glue: inherited clustering methods use native public lifecycle owners.
    # Bind their saved Host classes to these exact CPU modules, independently
    # of the installation's selected GPU mode. Runtime never calls _HostBound._bind.
    # `rows`: (host class, family, module or refusal text, reader name).
    from types import ModuleType
    from ._native_family_bridge import shared_context
    snapshots = snapshot(context, tuple(row[2] for row in rows))  # glue: the rows' fixed host bindings
    shared = shared_context()
    host_routes = list(shared.get('family_host_binding_connections', ()))
    for cls, family, module, reader in rows:  # glue: fixed CPU owner connections at import
        host_routes.append((cls, family, module,
                            snapshots[module] if type(module) is ModuleType else (), reader))
    shared['family_host_binding_connections'] = tuple(host_routes)
