"""Source/connection contracts; compiled public behavior has separate probes."""
import ast
from pathlib import Path
import re
import sys
from types import ModuleType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from boundary_keys_plain import plain  # noqa: E402
CONNECTOR = ROOT / 'bindings/mojolearn/_native_params_setter.py'


def _linear_source():
    """The linear classes' source as one module body: they are defined one module per algorithm
    (`_linear_common.py` and `_linear_<algorithm>.py`, lane py-algo-a) behind `_expansion_linear.py`."""
    paths = sorted((ROOT / 'bindings/mojolearn').glob('_linear_*.py'))
    return ast.Module(body=[node for path in paths for node in ast.parse(path.read_text()).body], type_ignores=[])


def constants():
    tree = ast.parse(CONNECTOR.read_text())
    return {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ('_CLASSES', '_FITTED_FIELDS')}


def test_selected_constructors_are_exact_native_field_assignment_schemas():
    source = _linear_source()
    classes = {node.name: node for node in source.body if isinstance(node, ast.ClassDef)}
    helpers = {node.name: node for node in source.body if isinstance(node, ast.FunctionDef)}
    selected = constants()['_CLASSES']
    assert len(selected) == 19

    def fields(function, environment):
        result = {}
        def assign(target, value):
            if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple):
                assert len(target.elts) == len(value.elts)
                for left, right in zip(target.elts, value.elts):
                    assign(left, right)
            else:
                assert isinstance(target, ast.Attribute) and ast.unparse(target.value) == 'self'
                assert isinstance(value, ast.Name), 'new constructor validation/conversion requires a native plan'
                result[target.attr] = environment[value.id]
        for node in function.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    assign(target, node.value)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                assert ast.unparse(call.func) == '_glm_init' and not call.keywords
                helper = helpers['_glm_init']
                args = [environment[argument.id] for argument in call.args]
                result.update(fields(helper, dict(zip((a.arg for a in helper.args.args), args))))
            else:
                assert isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        return result

    for name in selected:
        initializer = next(node for node in classes[name].body if isinstance(node, ast.FunctionDef) and node.name == '__init__')
        names = [argument.arg for argument in initializer.args.args + initializer.args.kwonlyargs]
        environment = {name: name for name in names}
        result = fields(initializer, environment)
        assert result == {name: name for name in names if name != 'self'}, name


def test_subset_matches_existing_native_constructor_plans_and_inheritance():
    tree = ast.parse((ROOT / 'bindings/mojolearn/_native_msel_prep.py').read_text())
    loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For)
                and isinstance(node.target, ast.Tuple) and ast.unparse(node.target) == '(name, fit, classifier, weighted)')
    assert tuple(row[0] for row in ast.literal_eval(loop.iter)) == constants()['_CLASSES']
    tree = _linear_source()
    for name in ('_LinearClassifierMixin', '_LinearRegressorMixin'):
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
        assert ast.unparse(cls.bases[0]) == 'NativeParamsSetter'
    # Remaining families keep the full rebuild type(self)(**values); since
    # 4fe4a53c9d it runs natively (_generic_reset) behind one set_params call.
    mode = (ROOT / 'bindings/mojolearn/_mode.py').read_text()
    assert 'return _GENERIC_PARAMS(self, params, _GENERIC_PARAMS_CONTEXT)' in mode
    reset = (ROOT / 'bindings/full_reset_params_native_door.mojo').read_text()
    generic = reset.split('def _generic_reset(', 1)[1].split('\ndef ', 1)[0]
    assert 'return _generic_reset(model, params, context, depth)' in reset
    assert 'cpy.PyObject_Call(cls._obj_ptr, empty._obj_ptr, values._obj_ptr)' in generic
    assert generic.index('_merge(model, params, values, context, depth)') < generic.index('cpy.PyObject_Call(')


def test_owned_fitted_state_covers_all_linear_owner_writes():
    # The door and its per-group boundary files (the PACK functions publish).
    owner = '\n'.join(path.read_text() for path in sorted((ROOT / 'bindings').glob('x_linear_*.mojo')))
    # The owner writes through its held name keys (bindings/py_keys.mojo):
    # `nk[].k_<name>` is the key of the field `<name>`.
    writes = set(re.findall(r'py_setitem\(fields, nk\[\]\.k_(\w+)', owner))
    assert writes
    assert writes <= set(constants()['_FITTED_FIELDS'])
    assert not [line for line in owner.splitlines() if 'py_setitem(fields,' in line
                and not re.search(r'py_setitem\(fields, nk\[\]\.k_\w+', line)]


def test_connection_never_constructs_or_calls_estimators():
    values = constants()
    package = ModuleType('_native_setter_fixture')
    package.__path__ = []
    linear = ModuleType(package.__name__ + '._expansion_linear')
    package._expansion_linear = linear
    bridge = ModuleType(package.__name__ + '._native_classical_bridge')
    bridge._numpy_free_context = lambda: {}
    lifetime = ModuleType(package.__name__ + '._native_owner_lifetime')
    lifetime.connect_owner_context = lambda context: context.update(ownership_connected=True)
    def forbidden(*args, **kwargs):
        raise AssertionError('Python constructor or parameter callback ran')
    registry = {}
    for name in values['_CLASSES']:
        cls = type(name, (), dict(__init__=forbidden, get_params=forbidden, set_params=forbidden))
        setattr(linear, name, cls)
        registry[cls] = dict(init=None, forest=None, initial_fields={}, parameters=('alpha',))
    splitter = type('KFold', (), dict(__init__=forbidden))
    registry[splitter] = dict(parameters=('n_splits',))
    before = {cls: dict(vars(cls)) for cls in registry}
    tree = ast.parse(CONNECTOR.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'connect')
    namespace = dict(values, __package__=package.__name__, _CONTEXT={'plans': {}, 'ready': False})
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(CONNECTOR), 'exec'), namespace)
    metadata = {'plans': {}}
    with patch.dict(sys.modules, {package.__name__: package, linear.__name__: linear,
                                 bridge.__name__: bridge, lifetime.__name__: lifetime}):
        namespace['connect']({'family_msel_estimators': registry,
                              'family_msel_splitter_layouts': {splitter: object()}}, metadata)
    assert len(namespace['_CONTEXT']['plans']) == 19
    assert namespace['_CONTEXT']['parameter_metadata'] is metadata
    assert namespace['_CONTEXT']['ready']
    assert namespace['_CONTEXT']['ownership']['ownership_connected']
    assert namespace['_CONTEXT']['splitter_plans'][splitter] is registry[splitter]
    assert splitter not in namespace['_CONTEXT']['plans']
    assert all(dict(vars(cls)) == fields for cls, fields in before.items())
    for cls, row in namespace['_CONTEXT']['plans'].items():
        assert row['constructor'] is registry[cls]


def test_public_setter_is_one_binding_call_and_registration_has_correct_indent():
    tree = ast.parse(CONNECTOR.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    setter = next(node for node in cls.body if isinstance(node, ast.FunctionDef))
    body = setter.body[1:]
    assert len(body) == 1 and isinstance(body[0], ast.Return)
    assert ast.unparse(body[0].value) == '_ENTRY(self, params, _CONTEXT)'
    registration = (ROOT / 'bindings/_mojolearn_tokenizer_host.mojo').read_text()
    assert '\n        module.def_py_c_function(params_setter_c, "params_setter_native_call")\n' in registration
    assert '\n        module.def_py_c_function(params_metadata_c, "params_metadata_native_call")\n' in registration


def test_setter_preserves_references_and_never_invokes_python_estimator_protocols():
    source = plain('bindings/params_setter_native_door.mojo', (ROOT / 'bindings/params_setter_native_door.mojo').read_text())
    for forbidden in ('Python.import_module', 'msel_clone_parameter', '.get_params(', '.set_params(', '.__init__(', 'fields.clear'):
        assert forbidden not in source
    assert 'py_setitem(fresh, parameters[i], values[parameters[i]])' in source
    assert 'Py_EnterRecursiveCall' in source and 'Py_LeaveRecursiveCall' in source
    assert '_release_admit(fields[fitted[i]], context, seen)' in source
    assert 'native_release_weakrefs(item, context["ownership"])' in source
    assert 'native_release_admit(item, context["ownership"])' in source
    assert 'py_call(b.id' not in source
    assert 'PythonObject(Int(item._obj_ptr))' in source
    assert '_constructor_layout(item, fields, context["splitter_plans"][kind])' in source


def test_native_slots_setter_and_getter_connection_order_preserves_snapshots():
    source = (ROOT / 'bindings/mojolearn/_families.py').read_text()  # the package's class connections
    calls = ('_connect_public_attributes(', '_connect_native_cv(',
             '_connect_params_setter(', '_connect_params_metadata_classes(')
    positions = [source.index(call) for call in calls]
    assert positions == sorted(positions)


def test_reset_marker_preserves_legacy_user_fields_but_new_fit_wins():
    source = plain('bindings/mode_metadata_native_door.mojo', (ROOT / 'bindings/mode_metadata_native_door.mojo').read_text())
    start = source.index('def _fitted(')
    end = source.index('\ndef _class_fields', start)
    body = source[start:end]
    assert body.index('"_mojolearn_fitted"') < body.index('"_mojolearn_params_reset"') < body.index('name.endswith("_")')


def test_registered_native_inits_mirror_their_constructor_bodies():
    # _mode._connect_native_init registrations (census d95f805cce): the generic
    # set_params rebuild calls the native constructor with these argument
    # tuples instead of the Python __init__ body, so each must be that body's
    # argument tuple, in order (None for a literal None argument).
    seen = 0
    # the trees' native constructors are connected by the modules that define the classes (lane py-algo-a)
    for path in ('bindings/mojolearn/ensemble.py', 'bindings/mojolearn/_trees_dart.py',
                 'bindings/mojolearn/_trees_explainers.py'):
        tree = ast.parse((ROOT / path).read_text())
        names = {node.targets[0].id: node.value for node in tree.body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
        classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        for node in tree.body:
            call = node.value if isinstance(node, ast.Expr) else None
            if not (isinstance(call, ast.Call) and getattr(call.func, 'id', '') == '_connect_native_init'):
                continue
            cls, _, operation, registered, _ = call.args
            registered = ast.literal_eval(names[registered.id] if isinstance(registered, ast.Name) else registered)
            init = next(item for item in classes[cls.id].body
                        if isinstance(item, ast.FunctionDef) and item.name == '__init__')
            body = next(n for n in ast.walk(init) if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == '_TREES')
            assert ast.unparse(body.args[1]) == ast.unparse(operation), cls.id
            assert tuple(None if isinstance(e, ast.Constant) else e.id for e in body.args[2].elts) == registered, cls.id
            seen += 1
    assert seen == 7
