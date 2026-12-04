"""Shared packed CPU/GPU transport admission; source-only, no runtime claim."""
import ast
import re
from pathlib import Path
from check_generation_native_boundary import audit
ROOT = Path(__file__).resolve().parents[1]
# A packed wrapper of the bindings: `def <name>_binding(a_, i_, f_)` up to the next top-level line.
PACKED = re.compile(r'^def (\w+)_binding\(a_: PythonObject, i_: PythonObject, f_: PythonObject\) raises -> PythonObject:\n(.*?)(?=^\S|\Z)', re.M | re.S)


def unpack(source):
    """(name, None, body) of every packed wrapper. The descriptor tables beside them
    (x_neighbors/native_descriptor_{device,host}.mojo) are hand-maintained since 2026-12-03
    (their generator was deleted); this test keeps the two from drifting."""
    return [(name, None, body) for name, body in PACKED.findall(source)]


def test_generated_tables_preserve_current_wrapper_schemas_and_native_calls():
    for suffix, target in [('', 'device'), ('_host', 'host')]:
        old = (ROOT / f'bindings/_mojolearn_x_neighbors{suffix}.mojo').read_text()
        new = (ROOT / f'x_neighbors/native_descriptor_{target}.mojo').read_text()
        rows = unpack(old)
        assert len(rows) == 72  # lane dead-ops: knn_sq, pcs, ls_laplacian, knn_impute_cells unexported
        for name, _, body in rows:
            new_body = re.search(rf'^def xn_native_{name}\(.*?(?=^def |\Z)', new, re.M | re.S).group()
            assert re.findall(r'\bop_\w+\(', body) == re.findall(r'\bop_\w+\(', new_body), (target,name)
        assert 'np < xn_min_ints(op)' in new  # optional nan_cells flag retained
        assert new.index('na != shape[0]') < new.index('native_descriptor_words(aa, na)')
    _, violations = audit(ROOT, ('x_neighbors.native_descriptor_device','x_neighbors.native_descriptor_host'))
    assert not violations, violations


def test_existing_provider_is_admitted_outside_packed_operation_loops():
    text = (ROOT / 'providers/python/x_neighbors_descriptor_pyapi_door.mojo').read_text()
    admission = (ROOT / 'providers/python/x_neighbors_admission_pyapi_door.mojo').read_text()
    assert 'struct ' not in text and 'struct ' not in admission
    assert 'downcast_value_ptr[CompiledBindingSnapshot]' in text
    assert 'neural_descriptor_connect(factory, String(XN_ABI_NAME), XN_OPERATION_COUNT)' in admission
    execute = text[text.index('def xn_execute'):]
    assert 'neural_descriptor_connect' not in execute and 'xn_admit(' not in execute
    assert 'neural_descriptor_execute(snapshot[].provider, xn_operation_id(name), a, p, f)' in execute
    for filename in ('neighbors_local_native_door','neighbors_semi_native_door','neighbors_graph_native_door'):
        source = (ROOT / 'bindings' / (filename+'.mojo')).read_text()
        if filename == 'neighbors_graph_native_door':
            # lane perf-fix-12a: the graph route dispatches first and admits once inside each
            # operation's branch (the 0f0842675b operations before the single-cell ones).
            route = source[source.index('def _neighbors_graph_operation_route'):]
            route = route[:route.index('# an unknown operation')]
            branches = route.split('    if operation == ')[1:]
            assert branches and all(b.count('xn_admit_arguments(') == 1 for b in branches), filename
        else:
            assert source.count('args = xn_admit_arguments(args, context)') == 1
        # Every step of these doors runs on one typed connection (the image's native descriptor
        # entry) inside a single GIL release; no door packs Python lists for a named xn_* export.
        assert 'xn_execute(' not in source and 'Python.list(classical_address' not in source, filename
        # LocalOutlierFactor and KNNImputer left the local door for the XNEIGHBORS member (wave 4i): its
        # NearestCentroid steps run on NcConnection.
        assert ('LofConnection(' in source or 'NcConnection(' in source) and 'with GILReleased(Python()):' in source, filename
    # OneClassSVM admits its binding once per public operation and runs every step on one typed
    # connection (OcConnection: the native driver), never a named per-step provider lookup.
    # Wave 4i: the door is the XNEIGHBORS member adapter (providers/python/xneighbors_public_door.mojo).
    ocsvm = (ROOT / 'providers/python/xneighbors_public_door.mojo').read_text()
    operation = ocsvm[ocsvm.index('def xn_ocsvm_public_operation('):]
    assert operation.count('oc_binding_unpack(model, args[0], context)') == 1
    assert operation.count('OcConnection(binding)') == 1
    unpack = (ROOT / 'bindings/svc_ocsvm_boundary_unpack.mojo').read_text()
    assert unpack.count('return xn_admit(binding)') == 1 and 'xn_execute(' not in ocsvm + unpack


def test_selected_public_method_bodies_have_no_python_binding_lookup():
    # the neighbors classes are defined one module per algorithm (lane py-algo-a): read them as one body
    paths = sorted((ROOT / 'python/mojolearn').glob('_neighbors_*.py')) + [ROOT / 'python/mojolearn/_svm_one_class.py']
    tree = ast.Module(body=[node for path in paths for node in ast.parse(path.read_text()).body], type_ignores=[])
    seen = 0
    for n in ast.walk(tree):
        if not (isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_NATIVE' and len(n.args)>=3):
            continue
        op=n.args[1]
        # The operation is a named code on the family's table (`_OP.family_xn_loc_lof_fit`).
        name = op.attr if isinstance(op,ast.Attribute) and isinstance(op.value,ast.Name) and op.value.id=='_OP' else (
            op.value if isinstance(op,ast.Constant) and isinstance(op.value,str) else '')
        if not name.startswith(('family_xn_loc_','family_xn_semi_','family_xn_graph_','family_svc_ocsvm_')):
            continue
        if isinstance(n.args[0],ast.Name) and n.args[0].id=='self':
            assert isinstance(n.args[2].elts[0],ast.Constant) and n.args[2].elts[0].value is None
            seen += 1
    assert seen >= 30


def test_capabilities_are_operation_local_and_do_not_mutate_cached_provider():
    snapshot = (ROOT/'providers/python/compiled_binding_snapshot_pyapi_door.mojo').read_text()
    assert 'var provider: PythonObject' in snapshot and 'var capabilities: List[Int]' in snapshot
    assert 'def execute' not in snapshot and 'neural_descriptor_execute' not in snapshot
    source = (ROOT/'providers/python/x_neighbors_admission_pyapi_door.mojo').read_text()
    assert 'var capabilities = neural_descriptor_execute(provider, xn_operation_id("capabilities"), [], [], [])' in source
    assert 'CompiledBindingSnapshot(provider, binding, String(XN_ABI_NAME), mode, [capabilities])' in source
    assert 'capabilities[0]' in source
