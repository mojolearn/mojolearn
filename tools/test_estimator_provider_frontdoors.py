"""Enforce one-call frontdoors; these source checks do not qualify runtime paths."""
import ast
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from boundary_keys_plain import plain  # noqa: E402


def _door(rel):
    """A door's by-name text (bw2-cluster: the cluster doors read held keys)."""
    return plain(rel, (ROOT / rel).read_text())

def _package_source(filename):
    """One package file's syntax tree; the cluster door's classes are defined one module per algorithm
    (`_cluster_common.py` and `_cluster_<algorithm>.py`, lane py-algo-a) and are read as one body."""
    if filename != '_expansion_cluster.py':
        return ast.parse((ROOT / 'python/mojolearn' / filename).read_text())
    paths = sorted((ROOT / 'python/mojolearn').glob('_cluster_*.py'))
    return ast.Module(body=[node for path in paths for node in ast.parse(path.read_text()).body], type_ignores=[])

def _cluster_lifecycle():
    """The cluster lifecycle's UNPACK and PACK files (one door until the split), by-name."""
    return ''.join(_door('providers/python/cluster_public_lifecycle_pyapi_%s.mojo' % part) for part in ('unpack', 'pack'))


def test_selected_frontdoors_delegate_binding_admission_after_native_entry():
    expected = {
        'svm.py': {'LinearSVC': {'fit','predict','decision_function','score'},
                   'LinearSVR': {'fit','predict','score'}},
        '_svm_impl.py': {'SVC': {'fit','predict','predict_proba','predict_log_proba','decision_function','score'},
                        'SVR': {'fit','predict','score'}},
        '_expansion_cluster.py': {
            '_CentersMixin': {'predict', 'transform', 'fit_predict', 'fit_transform', 'score'},
            'MiniBatchKMeans': {'fit', 'partial_fit'},
            'BisectingKMeans': {'fit', 'predict'},
            'MeanShift': {'fit', 'predict', 'fit_predict'},
            'OPTICS': {'fit', 'fit_predict'},
            'AffinityPropagation': {'fit', 'predict', 'fit_predict'},
            'BayesianGaussianMixture': {'fit', 'fit_predict', 'predict', 'predict_proba', 'score_samples', 'score'},
        },
        'cluster.py': {'KMeans': {'fit','predict','transform','fit_predict','fit_transform'}},
    }
    checked = set()
    for filename, classes in expected.items():
        module = _package_source(filename)
        for cls in (n for n in module.body if isinstance(n, ast.ClassDef) and n.name in classes):
            for method in (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in classes[cls.name]):
                calls = [n for statement in method.body for n in ast.walk(statement) if isinstance(n, ast.Call)]
                assert len(calls) == 1, (filename, cls.name, method.name)
                call = calls[0]
                assert isinstance(call.func, ast.Name) and call.func.id == '_NATIVE'
                assert isinstance(call.args[2].elts[0], ast.Constant) and call.args[2].elts[0].value is None
                checked.add((filename, cls.name, method.name))
    assert len(checked) == sum(len(methods) for classes in expected.values() for methods in classes.values())

def test_one_shared_admission_helper_keeps_explicit_internal_arguments():
    source = (ROOT / 'providers/python/estimator_binding_pyapi_door.mojo').read_text()
    assert 'if len(args) == 0 or args[0] is not None:' in source
    assert 'estimator_binding(model, name, context)' in source
    family = (ROOT / 'bindings/family_native_door.mojo').read_text()
    # lane family-host-split-1: the family door by release family; k-means' and the neighbor family's step
    # moved whole to the cluster door, SVC/SVR's and OneClassSVM's stay in the kernel door
    cluster = (ROOT / 'bindings/classical_cluster_door.mojo').read_text()
    for name in ('_mojolearn_svm', '_mojolearn_x_neighbors'):
        assert f'estimator_arguments(model, "{name}", args, context)' in family
    for name in ('_mojolearn', '_mojolearn_x_neighbors'):
        assert f'estimator_arguments(model, "{name}", args, context)' in cluster
    family += cluster
    # 37eb54d381: LinearSVC / LinearSVR hold their driver on the device route
    # (linear_svc_route); the per-call `_mojolearn_estimators` step is gone.
    assert 'estimator_arguments(model, "_mojolearn_estimators", args, context)' not in family


def test_import_connection_unwraps_host_proxy_without_attribute_callback(monkeypatch):
    import importlib.util
    import sys
    import types
    package = types.ModuleType('_provider_fixture'); package.__path__=[]
    backend = types.ModuleType('_provider_fixture._backend')
    class ModeSet:
        pass
    class HostBinding(types.ModuleType):
        def __getattr__(self, name):
            raise AssertionError('host facade hook must never be invoked')
    class NoGpuBinding(types.ModuleType):
        pass
    facade=HostBinding('fixture._mojolearn_x_neighbors')
    facade.__dict__['_HostBinding__basename']='_mojolearn_x_neighbors_host'
    real=types.ModuleType('fixture._host._mojolearn_x_neighbors_host')
    backend._ModeSet=ModeSet;backend._HostBinding=HostBinding;backend._NoGpuBinding=NoGpuBinding
    backend._CPU_ONLY="explicit CPU test fixture"
    backend._offers=lambda name,mode: mode=='identical'
    backend._vendor_fn=lambda name:'x_neighbors_vendor'
    backend._host_prefix=lambda basename:'x_neighbors_host'
    loaded=[]
    def load(basename):
        loaded.append(basename);return real
    backend.load_host_module=load
    def binding(name,mode):
        if mode!='identical':raise ValueError('host bindings are identical only')
        return facade
    backend.binding=binding
    monkeypatch.setitem(sys.modules,package.__name__,package)
    monkeypatch.setitem(sys.modules,backend.__name__,backend)
    spec=importlib.util.spec_from_file_location('_provider_fixture.bridge',ROOT/'python/mojolearn/_native_family_bridge.py')
    bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
    context={};bridge.shared_context=lambda:context
    bridge.connect_bindings('_mojolearn_x_neighbors')
    modes=context['family_binding_connections']['_mojolearn_x_neighbors']
    assert modes['identical']==(real,real.__name__,'x_neighbors_host_numeric_mode')
    assert modes['fast'][0].startswith('ValueError:')
    assert loaded==['_mojolearn_x_neighbors_host']
    # A CPU-only process connects no second table: its own set is the CPU one.
    assert context['family_binding_connections_cpu']['_mojolearn_x_neighbors'][0].startswith('ImportError:')
    # A GPU installation: the CPU identical module beside the device one, loaded once at import;
    # a binding name without a CPU training binding records its refusal in words.
    backend._CPU_ONLY=None
    # The route table is the host surface manifest's, from its generated table
    # (_host_routes.routed_modules, lane host-surface-1), read once per process by
    # the bridge; `_backend._HOST_MODULES` is not read here.
    surface=types.ModuleType('_provider_fixture._host_routes')
    surface.routed_modules=lambda:{'_mojolearn_x_neighbors':'_mojolearn_x_neighbors_host'}
    monkeypatch.setitem(sys.modules,surface.__name__,surface)
    assert bridge._connect_cpu_binding(backend,'_mojolearn_x_neighbors')==(real,real.__name__,'x_neighbors_host_numeric_mode')
    refused=bridge._connect_cpu_binding(backend,'_mojolearn_other')
    assert len(refused)==1 and "device='cpu' is not available" in refused[0] and 'device=None' in refused[0]
    assert context['family_binding_offerings']['_mojolearn_x_neighbors']=={'identical':True,'fast':False}


def test_gpu_connection_loads_one_tier_and_no_cpu_image_until_asked(monkeypatch):
    # lane perf-leftovers-1 (perf-audit-11 A15): on a GPU installation `connect_bindings` loads the default tier
    # only and no CPU image; `connect_tier` and the CPU pending fill load the rest once, when asked.
    import importlib.util
    import types
    package = types.ModuleType('_lazy_fixture'); package.__path__=[]
    backend = types.ModuleType('_lazy_fixture._backend')
    class ModeSet:
        pass
    class HostBinding(types.ModuleType):
        pass
    class NoGpuBinding(types.ModuleType):
        pass
    backend._ModeSet=ModeSet;backend._HostBinding=HostBinding;backend._NoGpuBinding=NoGpuBinding
    backend._CPU_ONLY=None
    backend._TIER_HOOKS=[]
    backend.default_mode=lambda:'identical'
    backend._offers=lambda name,mode: name!='_mojolearn_only_identical' or mode=='identical'
    backend._vendor_fn=lambda name:'x_vendor'
    backend._host_prefix=lambda basename:'x_host'
    loaded=[]
    def binding(name,mode):
        if not backend._offers(name,mode):raise ValueError('no '+mode+' tier')
        loaded.append((name,mode));return types.ModuleType(name+'.'+mode)
    backend.binding=binding
    host_loads=[]
    def load_host(basename):
        host_loads.append(basename);return types.ModuleType(basename)
    backend.load_host_module=load_host
    surface=types.ModuleType('_lazy_fixture._host_routes')
    surface.routed_modules=lambda:{'_mojolearn_a':'_mojolearn_a_host'}
    monkeypatch.setitem(sys.modules,package.__name__,package)
    monkeypatch.setitem(sys.modules,backend.__name__,backend)
    monkeypatch.setitem(sys.modules,surface.__name__,surface)
    spec=importlib.util.spec_from_file_location('_lazy_fixture.bridge',ROOT/'python/mojolearn/_native_family_bridge.py')
    bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
    context={};bridge.shared_context=lambda:context;bridge._CONTEXT=context
    bridge.connect_bindings('_mojolearn_a','_mojolearn_only_identical')
    modes=context['family_binding_connections']
    assert loaded==[('_mojolearn_a','identical'),('_mojolearn_only_identical','identical')]
    assert 'fast' not in modes['_mojolearn_a']
    # a tier the name does not offer records its refusal at once, with no load
    assert modes['_mojolearn_only_identical']['fast'][0].startswith('ValueError:')
    assert context['family_binding_offerings']['_mojolearn_a']=={'identical':True,'fast':True}
    assert host_loads==[] and context['family_binding_connections_cpu']=={}
    # the first selection of the other tier connects it for every name, once
    bridge.connect_tier('fast')
    assert modes['_mojolearn_a']['fast'][0].__name__=='_mojolearn_a.fast'
    bridge.connect_tier('fast')
    assert loaded.count(('_mojolearn_a','fast'))==1
    # a name connected after that loads both tiers at once
    bridge.connect_bindings('_mojolearn_b')
    assert ('_mojolearn_b','fast') in loaded and ('_mojolearn_b','identical') in loaded
    # the first device="cpu" selection loads the CPU images of the names connected so far
    bridge._connect_cpu_pending()
    assert host_loads==['_mojolearn_a_host']
    assert context['family_binding_connections_cpu']['_mojolearn_a'][0].__name__=='_mojolearn_a_host'
    assert "device='cpu' is not available" in context['family_binding_connections_cpu']['_mojolearn_b'][0]
    assert bridge._CPU_PENDING==[]
    # FAULT ARM: the native resolver reaches the tier hook only on a record miss (an unloaded tier)
    source=(ROOT/'providers/python/estimator_binding_pyapi_door.mojo').read_text()
    assert 'record = _estimator_tier_connect(modes, selected_mode, name, context)' in source
    assert 'if record is None and device_cpu_connect_late(context):' in source


def test_native_admission_preserves_mode_check_and_live_host_replacement():
    source=(ROOT/'providers/python/estimator_binding_pyapi_door.mojo').read_text()
    assert 'context["family_binding_offerings"][name][selected_mode]' in source
    # bc9d3e04b8: the live sys.modules slot is read from the caller's admitted sys module. Since lane dw-core
    # (2026-11-20) the selection below runs when an estimator's binding route resolves (first operation, a new
    # binding name, a changed mode object, a new constructor call or set_params), not at every call; a call
    # without an estimator still runs it every time.
    assert 'device_binding_held(model, name, check_mode, requested, default_mode, context)' in source
    assert 'context["family_binding_connections_cpu"]' not in source and 'py_get(context, "family_binding_connections_cpu")' in source
    assert 'device_cpu_fast()' in source
    assert 'py_get(sys_module.modules, record[1])' in source
    assert 'call.module("sys")' in source and 'native_loaded_module("sys")' in source
    assert 'neural_descriptor_entry(module, reader, False)' in source
    assert 'if got != expected:' in source
    assert 'native host binding must be an exact extension module' in source
    assert '.load_host_module(' not in source and '._HostBinding' not in source


def test_cluster_native_boundary_refuses_initializer_callbacks_before_array_conversion():
    source = _door('bindings/cluster_fit_public_native_unpack.mojo')
    assert 'def _callable_init(' not in source
    helper = source.split('def _init_array(', 1)[1].split('\ndef ', 1)[0]
    assert helper.index('PyCallable_Check') < helper.index('_f32(init,')
    assert 'pass explicit initial centers' in helper
    seed = source.split('def _seed(', 1)[1].split('def _weights(', 1)[0]
    assert 'py_type(random_state) is not b.int' in seed


def test_cluster_classes_disable_python_decorators_and_keep_numeric_mode_signature():
    module = _package_source('_expansion_cluster.py')
    classes = {node.name: node for node in module.body if isinstance(node, ast.ClassDef)}
    flags = [node for node in classes['_XCluster'].body if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == '_mojolearn_native_public'
                     for target in node.targets)]
    assert len(flags) == 1 and flags[0].value.value is True
    for name in ('MiniBatchKMeans', 'BisectingKMeans', 'MeanShift', 'OPTICS',
                 'AffinityPropagation', 'BayesianGaussianMixture'):
        initializer = next(node for node in classes[name].body
                           if isinstance(node, ast.FunctionDef) and node.name == '__init__')
        assert 'numeric_mode' in [arg.arg for arg in initializer.args.kwonlyargs], name
        for method in (node for node in classes[name].body if isinstance(node, ast.FunctionDef)
                       and node.name in ('fit', 'partial_fit', 'fit_predict', 'fit_transform')):
            call = next(node for node in ast.walk(method) if isinstance(node, ast.Call))
            assert isinstance(call.args[2].elts[-1], ast.Name) and call.args[2].elts[-1].id == 'y'


def test_cluster_lifecycle_keeps_required_checks_and_result_wrapping_native():
    source = _cluster_lifecycle()
    for required in ('classical_check_x(', 'classical_require_fitted(', 'estimator_feature_check(',
                     'estimator_fit_begin(', 'estimator_fit_end(', 'estimator_fit_complete(',
                     'native_array_ndarray_view(', 'host_inference_scalar('):
        assert required in source
    assert 'finally:\n        if fitting:\n            estimator_fit_end(model, depth)' in source
    assert 'Python init callbacks are not accepted' in source


def test_cluster_context_lookup_cannot_enter_module_getattr():
    source = _cluster_lifecycle()
    assert 'native_loaded_module("mojolearn._native_public_attributes")._CONTEXT' not in source
    assert 'py_get(module_fields, "_CONTEXT")' in source
    assert 'py_type(attributes) is not b.dict' in source


def test_cluster_learned_scalars_have_numeric_dtype_admission():
    source = _cluster_lifecycle()
    learned = source.split('var learned =', 1)[1].split('return fields', 1)[0]
    for name in ('n_features_in_', '_partial_batch', '_partial_init', '_partial_state', 'n_steps_', 'lower_bound_'):
        assert name in learned
    assert 'host_inference_scalar(value, context)' in learned
    assert '_scalar_state(value, context)' in learned
    assert '_scalar_state(value[0], context)' in learned
