# SPDX-License-Identifier: Apache-2.0
"""Import-time connections for shared native fitted-state and binary metadata."""
from types import BuiltinFunctionType, FunctionType, MethodType, ModuleType


def connect():
    from . import _backend
    from ._native_host_owner import _binding
    _backend.default_mode()
    entry = _binding()._module.mode_metadata_native_call
    if type(entry) is not BuiltinFunctionType:
        raise TypeError('mode metadata requires a compiled native entry')
    return entry, dict(backend_fields=vars(_backend), mode_codes=dict(_backend._CODE_MODE),
                       plans={})


def connect_generic_attributes():
    # glue: the generic attribute slot's entry; its admission context is the
    # public attributes context, linked by _native_public_attributes.connect_classes.
    from ._native_host_owner import _binding
    module = _binding()._module
    entry = module.public_attribute_generic_slot_native_call
    factory = module.classical_attribute_descriptor
    if type(entry) is not BuiltinFunctionType or type(factory) is not BuiltinFunctionType:
        raise TypeError('generic public attributes require compiled native entries')
    context = dict(attributes=None)
    return factory(MethodType(entry, context)), context


def connect_generic_params():
    # glue: the generic parameter setter shares the full-reset owner's entry
    # and context; _native_full_reset_params fills the context at package import.
    from ._native_host_owner import _binding
    entry = _binding()._module.full_reset_params_native_call
    if type(entry) is not BuiltinFunctionType:
        raise TypeError('generic parameter setters require a compiled native entry')
    return entry, dict(plans={}, missing=object(), ready=False, originals={}, generic_setter=None,
                       native_inits={})


def connect_classes(context, package):
    # glue: called once after package classes and their native descriptors exist
    import sys
    from . import _backend, _mode
    # The binding protocols of the loaded families only (lane
    # lazy-family-import): a class's _bind comes from its own ancestry, so its
    # protocol module is loaded whenever the class is. `_hierarchy_impl` adds
    # no protocol of its own.
    def loaded(name):
        return sys.modules.get(package.__name__ + '.' + name)
    known = {_mode.NumericModeMixin._bind: 'standard'}
    forest, tsa, host = loaded('_forest_protocol'), loaded('_tsa_impl'), loaded('_classical_host')
    if forest is not None:
        known[forest.ForestProtocol._bind] = 'forest'
    if tsa is not None:
        known[tsa.ExponentialSmoothing._bind] = 'standard'
    if host is not None:
        known[host._HostBound._bind] = 'host'
        # The GP classifier's own `_bind` is known once its family's host module
        # (`_host_kernel`) is loaded and has entered the class in `_classical_host`'s
        # namespace; read from the namespace, never by attribute (which would import
        # the kernel family for every host importer; lane host-glue-split-1).
        host_gpc = vars(host).get('HostGaussianProcessClassifier')
        if host_gpc is not None:
            known[host_gpc._bind] = 'host_gp'
    classes = set()
    for name, module in tuple(sys.modules.items()):  # glue: loaded package class metadata
        if name == package.__name__ or name.startswith(package.__name__ + '.'):
            if type(module) is ModuleType:
                classes.update(value for value in vars(module).values()  # glue: exact ordinary class identities
                               if type(value) is type and issubclass(value, _mode.NumericModeMixin))
    connected = {}
    for cls in classes:  # glue: fixed built-in readback routes, never a runtime resolver
        if cls in context['plans']:
            continue  # connected when its family first loaded
        mro = type.__dict__['__mro__'].__get__(cls)
        namespaces = tuple(type.__dict__['__dict__'].__get__(base) for base in mro)  # glue: native class dictionary metadata
        bind = next((row['_bind'] for row in namespaces if '_bind' in row), None)  # glue: import-time inherited binding method identity
        basename = next((row['_BINDING'] for row in namespaces if '_BINDING' in row), None)  # glue: import-time inherited binary name
        if type(bind) is not FunctionType or bind not in known or type(basename) is not str:
            # A class without the protocol does not receive a guessed route.
            continue
        # A plan serves only the shared read-back door (`numeric_mode_used`,
        # `vendor_used` of NumericModeMixin, and a family door that calls its
        # `_readback`). A class that answers both from its own owner and
        # says so (`_mojolearn_readback_plan = False`: the neural blocks
        # answer from their device route) never reads one: none is built, and
        # its binaries are not loaded here for it (lane dw-core round 2; the
        # block plans were built and unused).
        if next((row['_mojolearn_readback_plan'] for row in namespaces if '_mojolearn_readback_plan' in row), True) is False:  # glue: inherited class marker
            continue
        route = known[bind]
        actual = host._HOST_BASENAMES.get(basename, basename) if route == 'host' else basename
        if route == 'host_gp':
            import os
            actual = (host._GPC_HOST_INFERENCE_BASENAME
                      if os.path.exists(_backend.host_module_path(host._GPC_HOST_INFERENCE_BASENAME))  # import-time: import-time explicit HostGaussianProcessClassifier metadata, not a GPU fallback
                      else host._GPC_HOST_BASENAME)
        modes = {}
        for mode in ('identical', 'fast'):  # glue: connect existing supported mode binaries, no new fast campaign
            key = (route in ('host', 'host_gp'), actual, mode)
            if key not in connected:
                try:
                    module = (_backend.load_host_module(actual) if key[0] else _backend.binding(actual, mode))  # import-time: import-time explicit Host* readback; GPU classes retain their GPU binding
                    leaf = module.__name__.rsplit('.', 1)[-1]
                    vendor_name = _backend._vendor_fn(leaf)
                    mode_name = vendor_name.removesuffix('_vendor') + '_numeric_mode'
                    mode_entry = getattr(module, mode_name, None)
                    if mode_entry is None:
                        # a binary with no read-back under its own name reports its one compiled mode through the
                        # UMAP read-back it carries (the metrics binary). Lane untangle-bridges-2 (2026-12-02): this
                        # tested `leaf` against the metrics binding's name, which charged the metrics family to every
                        # lane whose classes read mode metadata (121 neural lanes); the same binary answers.
                        mode_entry = getattr(module, 'umap_numeric_mode', None)
                    try:
                        vendor_entry = getattr(module, vendor_name, None)
                    except (ImportError, AttributeError):
                        vendor_entry = None
                    for entry in (mode_entry, vendor_entry):  # glue: exact compiled read-back ABI identities
                        if entry is not None and type(entry) is not BuiltinFunctionType:
                            raise TypeError('mode metadata cannot call a Python binary read-back function')
                    pieces = module.__name__.split('.')
                    connected[key] = dict(mode=mode_entry, vendor=vendor_entry,
                                          legacy_mode=pieces[-2] if len(pieces) > 1 else None, error=None)
                except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as error:
                    # Retain the actual import-time refusal; native execution
                    # restores it without constructing/calling its Python class.
                    connected[key] = dict(error=error)
            modes[mode] = connected[key]
        context['plans'][cls] = dict(binding=basename, bind=bind, route=route, modes=modes)
