# SPDX-License-Identifier: Apache-2.0
"""Import-time plans for the compiled public parallel-driver boundary."""
from types import GetSetDescriptorType, ModuleType


def _binding(name, mode):
    # glue: resolve lazy host bindings once, before a public operation.
    from . import _backend
    try:
        module = _backend.binding(name, mode)
        module = _backend.exact_host_module(module)  # import-time: the CPU-only facade resolved to its compiled host module once
        if type(module) is not ModuleType:
            getattr(module, 'parallel_public_probe')
            raise ImportError('parallel driver requires a compiled binding')
        # The compiled owners admit only the exact extension module: they read
        # its dictionary natively (never a module __getattr__) and accept only
        # builtin entries whose owner is that module. A copied namespace was
        # refused by every owner ("native provider requires an exact compiled
        # module"), so every public multi-GPU call failed, even on one device.
        return module
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as error:
        return type(error).__name__ + ': ' + str(error)


def _class(cls):
    # glue: immutable class/storage identities read at import.
    mro = type.__dict__['__mro__'].__get__(cls)
    fields = tuple(type.__dict__['__dict__'].__get__(base) for base in mro)  # glue: fixed class ancestry
    descriptor = next(row['__dict__'] for row in fields if '__dict__' in row)  # glue: native instance dictionary
    if type(cls) is not type or type(descriptor) is not GetSetDescriptorType:
        raise TypeError('native parallel drivers require ordinary class dictionaries')
    names = ('__dict__', '__getattribute__', '__getattr__', '__setattr__', '__del__', '__init__',
             'fit', 'predict', 'predict_proba', 'transform', '_bind')
    hooks = tuple((base, name, row.get(name)) for base, row in zip(mro, fields) for name in names)  # glue: frozen storage/method identities
    return dict(mro=mro, fields_get=descriptor.__get__, hooks=hooks,
                kind=getattr(cls, '_estimator_type', None), parameters=tuple(getattr(cls, '_parameter_names', ())))


def arg(i):
    # glue: a plan recipe item: the public call's argument at position `i`.
    return ('arg', i)


def const(v):
    # glue: a plan recipe item: a fixed value.
    return ('constant', v)


def bind(n, mode='model'):
    # glue: a plan recipe item: the compiled binding `n`, in `mode`.
    return ('binding', n, mode)


#: The key of the refusal row every driver's plan table starts with
#: (`connect`): the native door raises the error of a table's FIRST row when the
#: estimator's class has none (bindings/parallel_public_native_door.mojo
#: `parallel_public_operation`). Before the plans were declared per family
#: (lane py-tables-1, 2026-11-28) that was the first family row of the name,
#: whose text the row below now carries; it is first whatever order the
#: families load in, and no class and no None (the resampling plans' key) is it.
REFUSAL = object()


def _adder(meta):
    # glue: the `add` of one connected plan table (a family's plan rows call it).
    plans, classes, device_args = meta['plans'], meta['classes'], meta['device_args']

    def add(name, cls, driver, operation, recipe, modules, *, entry=None, owner=None,
            mode='optional', check=None, output=None, method_arg=None, error=None, route='cooperative', numeric_mode_arg=None):
        # glue: the public call's fixed ABI, class identities and refusal text.
        key = cls if cls is not None else None
        plans.setdefault(name, {})[key] = dict(driver=driver, operation=operation, recipe=recipe,
            modules=modules, entry=entry, owner=owner, mode=mode, check=check, output=output, numeric_mode_arg=numeric_mode_arg,
            method_arg=method_arg, device_arg=device_args[name], error=error or ('requires mojolearn.' + cls.__name__ if cls else 'invalid parallel operation'), route=route)
        if cls is not None and cls not in classes:
            classes[cls] = _class(cls)
    return add


def _connect_bindings(meta, names=()):
    # glue: the compiled bindings the connected plans name (and `names`), each
    # connected once in both modes; a binding a later family's plans name is
    # connected when that family's plans are.
    plans, modules = meta['plans'], meta['modules']
    basenames={item[1] for group in plans.values() for spec in group.values() if 'recipe' in spec for item in spec['recipe'] if item[0]=='binding'}  # glue: fixed binding names
    basenames.update(name for group in plans.values() for spec in group.values() if 'modules' in spec for name in spec['modules'])  # glue: fixed plan bindings
    basenames.update(names)
    for name in sorted(basenames - set(modules)):  # glue: import-time binding connection
        modules[name] = {mode:_binding(name,mode) for mode in ('identical','fast')}


def _connect_ready(meta):
    # glue: run every waiting family's plan rows whose modules are imported
    # (a class whose module is not imported cannot be passed to a driver).
    import sys
    package = __name__.rpartition('.')[0]
    pending = meta['pending']
    ready = [row for row in pending  # glue: the waiting families (at most one row per plan family)
             if all(package + '.' + need in sys.modules for need in row[0])]
    if not ready:
        return
    add = _adder(meta)
    extra = []
    for row in ready:  # glue: once per family, at the import that loads it
        pending.remove(row)
        extra.extend(row[1](add, meta) or ())
    _connect_bindings(meta, extra)


def connect(context, drivers=None, families=()):
    """Connect a parallel driver module's plans, once, at its import.

    `drivers` maps each of the module's public operation names to
    `(device argument position, refusal text)`; `families` holds the plan
    rows of the families those operations serve, as `(modules, rows)`: `rows`
    runs once, when every module in `modules` is imported (now, or in the
    package's connection pass after the import that loads the last of them),
    and returns the extra binding names it needs. This module names no family."""
    # glue: no operation calls this function; each module connects at import.
    meta = context.get('parallel_public')
    if meta is None:
        from . import _backend, _native_family_bridge
        from . import _native_parallel_shard as shard
        family, _ = _native_family_bridge.connect("parallel")  # family_par_run (lane family-door-1)
        _backend.default_mode()
        # The keys a family's rows fill (pca, dense_solvers, decompositions: the
        # Gram check; forests, forest_classifier, trees_entry, trees_context: the
        # forest predictor) hold values no class matches until that family connects.
        meta = context['parallel_public'] = dict(plans={}, classes={}, modules={}, family=family,
            shard=shard._native_parallel_shard, backend=vars(_backend), cpu_only=_backend._CPU_ONLY is not None,
            pca=None, dense_solvers=(), decompositions=(), forests=(), forest_classifier=(),
            trees_entry=None, trees_context=None, device_args={}, pending=[], families=[])
        shard.register(context=context)
    for name, (device_arg, refusal) in (drivers or {}).items():  # glue: the module's fixed public operations
        meta['device_args'].setdefault(name, device_arg)
        meta['plans'].setdefault(name, {REFUSAL: dict(error=refusal)})
    for row in families:  # glue: the module's fixed plan families
        if row not in meta['families']:
            meta['families'].append(row)
            meta['pending'].append(row)
    _connect_ready(meta)


def refresh(context):
    # glue: re-read the frozen class/storage identities once, after the
    # package's last import-time class connection. The parallel modules
    # connect while mojolearn imports, before _native_public_attributes
    # installs native attribute slots (cls.__getattribute__, on eligible and
    # pending product classes and their product bases) and before the linear
    # constructors connect; a snapshot taken earlier refused every later
    # correct call with "parallel estimator methods or storage hooks changed".
    # A change after import is still refused.
    # Called after every family's class connections (lane lazy-family-import):
    # each class is re-read once, after the pass that connected its family.
    meta = context.get('parallel_public')
    if meta is None:
        return
    # A family imported after the driver modules connects its plan rows here,
    # after every class connection of the pass that loaded it (lane py-tables-1).
    if meta['pending']:
        _connect_ready(meta)
    for cls in tuple(meta['classes']):  # glue: fixed connected class identities
        if cls not in _REFRESHED:
            meta['classes'][cls] = _class(cls)
            _REFRESHED.add(cls)
    predictor = meta.get('predictor_class')
    if predictor is not None and predictor not in _REFRESHED:
        meta['predictor_layout'] = _class(predictor)
        _REFRESHED.add(predictor)


#: Classes whose final snapshot `refresh` has taken.
_REFRESHED = set()


def register_predictor(cls, context):
    # glue: a public class connects after its definition, never at construction.
    import _thread
    connect(context)
    meta=context['parallel_public']
    meta.update(predictor_class=cls,predictor_layout=_class(cls),lock_type=_thread.RLock)
