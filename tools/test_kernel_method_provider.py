"""Source admission/ownership checks; root separately executes public probes."""
import ast
import re
from pathlib import Path
from check_generation_native_boundary import audit

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    return (ROOT / path).read_text()

def body(source, name):
    return re.search(rf'^def {name}\(.*?(?=^def |\Z)', source, re.M | re.S).group()

def test_native_owner_dependencies_resolve():
    _, errors = audit(ROOT, ('kernel_methods.native_descriptor_dispatch', 'kernel_methods.descriptor_schema'))
    assert not errors, errors
    source = read('kernel_methods/native_descriptor_dispatch.mojo')
    assert 'PythonObject' not in source and 'py=' not in source
    assert 'native_descriptor_report(problem, context, sink)' in source

def test_public_frontdoors_only_enter_native_owner():
    module = ast.parse(read('python/mojolearn/kernel_methods.py'))
    expected = {'KernelRidge': {'fit', 'predict'}, 'Nystroem': {'fit', 'transform', 'fit_transform'},
                'RBFSampler': {'fit', 'transform', 'fit_transform'}}
    for cls in (node for node in module.body if isinstance(node, ast.ClassDef) and node.name in expected):
        for method in (node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in expected[cls.name]):
            calls = [node for node in ast.walk(method) if isinstance(node, ast.Call)]
            assert len(calls) == 1, (cls.name, method.name, [ast.unparse(n) for n in calls])
            assert isinstance(calls[0].func, ast.Name) and calls[0].func.id == '_NATIVE'

def test_shared_binding_admission_uses_live_registry_without_load_callbacks():
    source = read('providers/python/estimator_binding_pyapi_door.mojo')
    assert 'backend["_SETS"]' in source and 'fields["_modules"]' in source
    assert 'context["family_mode_set_fields"]' in source
    assert 'py_type(module) is not py_type(bi)' in source
    # No runtime calls to Python loader helpers or arbitrary mode-set hooks.
    for text in ('py_call(selected.', 'py_call(backend', '._bind(', '.load_set('):
        assert text not in source

def test_computation_transport_reuses_common_provider_and_resource():
    source = read('providers/python/kernel_method_descriptor_pyapi_door.mojo')
    assert 'struct ' not in source
    assert 'neural_descriptor_reuse(previous, factory' in source
    assert 'neural_descriptor_execute(native, operation' in source
    # The pickle state is PACK.
    source = read('bindings/kernel_methods_boundary_pack.mojo')
    assert 'state.pop, "_native_kernel_method_provider"' in source
    # The KernelRidge resident fit has ONE owner, released on the entry that made it (lane typed-core-L2,
    # wave 5b: the same property on the code that carries it since wave 4c). Was: the door's resident
    # record adopted by its provider with release operation 5 (`neural_descriptor_adopt(route.native, handle,
    # 5, [])`), closed on drop (`neural_descriptor_resource_close(held[3], [])`) and matched to the same
    # provider (`held[4] is route.native`). Now: the member state makes it once per fitted state on its
    # route's entry, keeps that entry, and releases it there by operation 5 before a refit or an import and
    # at the state's free.
    member = read('kernel_methods/kernel_ridge_member.mojo')
    assert '_KM_OP_KRR_RESIDENT_RELEASE = 5' in member
    assert 'km_call(_KM_OP_KRR_RESIDENT_RELEASE)' in body(member, '_release_handle')
    assert 'slot[].handle_entry = call[].route.entry' in body(member, '_resident')
    assert '_release_handle(slot[].handle_entry, handle)' in body(member, '_drop_handle')
    assert '_release_handle(entry, resident)' in body(member, '_lookup')
    # RUN is typed and holds no Python; every provider run is made with the GIL released. Was: the door's
    # `with GILReleased(Python()):` around `km_call_run(route.provider_id, call)` (`_km_run`, deleted in wave
    # 4c); now the member doors' `member_call` (the members run the same requests through the route's entry)
    # and the parallel RBFSampler leaf's `km_call_run`.
    run = read('kernel_methods/native_call_run.mojo')
    assert 'PythonObject' not in run and 'py=' not in run and 'std.python' not in run
    assert 'neural_descriptor_record_call(provider_id, call.operation, call.a, call.p, call.f)' in run
    for path in ('providers/python/member_kernel_ridge_boundary_door.mojo',
                 'providers/python/member_kernel_approx_boundary_door.mojo'):
        assert re.search(r'with GILReleased\(Python\(\)\):\n\s+_ = member_call\(', read(path)), path
    assert 'with GILReleased(Python()):\n        _ = km_call_run(provider_id, call)' in read('bindings/rbf_shard_transform_door.mojo')
    door = read('bindings/kernel_methods_native_door.mojo')
    assert 'Python.list(' not in door

def test_compound_transform_reuses_admitted_x_and_provider():
    source = read('bindings/kernel_methods_native_door.mojo')
    # X is admitted once per public operation by the dispatcher and handed to
    # the bodies as x_meta (312223206b, c251819d8a); no body re-admits it.
    # Lane typed-core-L2, wave 5b: the same property on the code that carries it since wave 4b (the door's
    # `_nys_fit` / `_rbf_fit` were deleted then): the public fit (and fit_transform) takes the admitted X, and
    # the member's fit_transform runs the same transform request on the same provider entry as its transform.
    part = body(read('providers/python/member_kernel_approx_boundary_door.mojo'), 'kernel_approx_public_fit')
    assert 'x_meta: ArrayMetadata' in part
    assert part.count('admit_family_meta(args[1]') == 0
    member = read('kernel_methods/kernel_approx_member.mojo')
    for operation in ('nys_transform', 'rbf_transform'):
        assert f'km_{operation}_call(' in body(member, '_transform_run')
    assert '_transform_run(slot, call)' in body(member, '_fit')
    _assert_x_admitted_once_per_operation(source)


def _assert_x_admitted_once_per_operation(source):
    # X is admitted into the door's ArrayPin (c7893b3b8d); a device-rows fold admits its own host array once instead.
    admit = 'admit_family_meta(args[1], 2, "X", context, x_pin, True)'
    for door in ('kernel_methods_operation', '_km_par_fit', '_km_par_apply'):
        assert body(source, door).count(admit) == 1, door
    operation = body(source, 'kernel_methods_operation')
    assert operation.count('admit_family_meta(fx.array, 2, "X", context, x_pin, True)') == 1
    inner = body(source, '_kernel_methods_operation')
    assert 'admit_family_meta(args[1]' not in inner
    # the member doors (providers/python/member_kernel_{ridge,approx}_boundary_door.mojo) take the admitted X
    for call in ('kernel_ridge_public_fit(model, args, context, x, x_pin, fold)',
                 'kernel_ridge_public_predict(model, args, context, x, x_pin, True, fold)',
                 'kernel_approx_public_fit(model, args[0], 0, False, context, x, x_pin)',
                 'kernel_approx_public_transform(model, args[0], 0, context, x, x_pin)',
                 'kernel_approx_public_transform(model, args[0], 1, context, x, x_pin)',
                 'kernel_approx_public_fit(model, args[0], 0, True, context, x, x_pin)',
                 'kernel_approx_public_fit(model, args[0], 1, False, context, x, x_pin)',
                 'kernel_approx_public_fit(model, args[0], 1, True, context, x, x_pin)'):
        assert call in inner, call

def test_native_transport_preserves_existing_numerical_owners_and_route_defines():
    native = read('kernel_methods/native_descriptor_dispatch.mojo')
    original = read('bindings/_mojolearn_kernel_methods.mojo')
    # 92e065b5e5 moved the pointer-fit and Nystroem-transform RUN bodies out of the binding into
    # kernel_methods/kernel_methods_binding_run.mojo: a binding's numerical owners include those of the RUN it calls.
    run_module = read('kernel_methods/kernel_methods_binding_run.mojo')
    runs = {m: body(run_module, m) for m in re.findall(r'^def (\w+)\(', run_module, re.M)}

    def with_runs(text):
        # inline each called RUN body at its call site, so the owners keep their call order
        return re.sub(r'\b(\w+_run)\(', lambda m: runs.get(m.group(1), '') + m.group(0), text)
    for name in ('kernel_ridge_fit', 'kernel_ridge_predict', 'kernel_ridge_fit_ptr', 'kernel_ridge_predict_ptr',
                 'kernel_ridge_resident_prepare', 'kernel_ridge_resident_release', 'kernel_ridge_predict_resident',
                 'nystroem_fit', 'nystroem_fit_ptr', 'nystroem_fit_transform_ptr', 'nystroem_transform',
                 'rbf_sampler_fit', 'rbf_sampler_transform'):
        a, b = with_runs(body(original, name + '_binding')), body(native, 'km_native_' + name)
        numerical = r'\b(?:_kernel_ridge_\w+_run|_nystroem_\w+_run|_rbf_sampler_\w+_run|kernel_ridge_\w+_into|kernel_ridge_resident_\w+|kernel_ridge_predict_resident|km_nystroem_\w+_run|nystroem_transform_ptr_into|rbf_sampler_transform_ptr_into)\('
        assert [v for v in re.findall(numerical, a) if not v.endswith("_binding(")] == re.findall(numerical, b), name
    assert 'Int(KRR_IDN_PTR_IN)' in native and 'Int(NYS_IDN_FIT_PTR_IN)' in native
    assert native.count('comptime if KM_FAST_PTR_IN:') == 2

def test_private_span_bounds_and_scalar_schemas_are_checked_before_dispatch():
    source = body(read('kernel_methods/native_descriptor_dispatch.mojo'), 'km_native_v1')
    assert source.index('na > 8') < source.index('native_descriptor_words(aa, na)')
    assert 'nf != np' in source
    assert 'operation == 6 and na != 3' in source
    assert 'operation == 5 and (na != 1 or np != 0)' in source
    # The typed request sizes its scalar vectors from the schema and refuses a
    # word set against the schema's mask (kernel_methods/native_call_run.mojo).
    source = read('kernel_methods/native_call_run.mojo')
    assert 'KmCall(operation, schema[0], schema[1])' in source
    assert 'if (self.mask & (1 << slot)) != 0:' in body(source.replace('    def word', 'def word'), 'word')
    assert source.index('buffers > 8') < source.index('neural_descriptor_record_admit(provider_id, call.operation)')


def test_common_array_metadata_snapshot_retains_owner_and_native_shape():
    source = read('providers/python/array_metadata_pyapi_door.mojo')
    # c7893b3b8d: the door's ArrayPin keeps the storage; the typed view (core/array_metadata.mojo) holds the CastIn.
    assert 'var keep: PythonObject' in source.split('struct ArrayPin', 1)[1]
    assert 'var source: CastIn' in read('core/array_metadata.mojo').split('struct ArrayMetadata', 1)[1]
    for field in ('value.shape', 'value.dtype', 'value.itemsize', 'value.strides'):
        assert source.count(field) == 1, field
    # The family admission (lane a2-admit-family, bindings/admitted_family_door.mojo):
    # the one-shot input snapshot, then the float32 pack from that snapshot;
    # both halves stay single-capture.
    family = read('bindings/admitted_family_door.mojo')
    conversion = body(family, 'admit_family_meta')
    assert 'admit_family_input(source, ndim, name, context, pin, dense, admitted, empty)' in conversion
    assert 'admit_family_cast(snapshot, pin, name, context, finite, refusal, defer_finite)' in conversion
    capture = body(family, 'admit_family_input')
    assert capture.count('array_shape_once(view, context)') == 1
    assert 'array_metadata_once(view, shape^, name, context, pin)' in capture
    pack = body(family, 'admit_family_cast')
    assert 'admitted_cast_f32(src.addr, src.s0, src.s1, src.rows, src.cols, src.itemsize, src.kind' in pack
    assert 'snapshot.replace_f32(address)\n        pin.keep = result' in pack
    source = read('bindings/kernel_methods_native_door.mojo')
    _assert_x_admitted_once_per_operation(source)
    ridge = read('providers/python/member_kernel_ridge_boundary_door.mojo')
    approx = read('providers/python/member_kernel_approx_boundary_door.mojo')
    for door, name in ((ridge, 'kernel_ridge_public_fit'), (ridge, 'kernel_ridge_public_predict'),
                       (approx, 'kernel_approx_public_fit'), (approx, 'kernel_approx_public_transform')):
        part = body(door, name)
        assert re.search(r'\bx(?:q)?_meta: ArrayMetadata', part.split(' raises', 1)[0]), name
        assert part.count('admit_family_meta(args[1]') == 0, name  # a host-gathered fold admits its own rows once
        for text in ('x.shape', 'xq.shape', 'x.size', 'xq.size', 'classical_address(x)', 'classical_address(xq)'):
            assert text not in part, (name, text)
    # the fitted X is the admission's own copy when it made one (pinned, read in place), else the
    # member state's one copy (MEMBER_EXPORT_OWN); never the caller's Array
    fit = body(ridge, 'kernel_ridge_public_fit')
    assert 'if x_meta.copied and x_meta.owned_writable:\n            x_keep = x_pin.keep' in fit
    assert 'own_x = True' in fit
    assert 'call.flags = MEMBER_EXPORT_OWN' in body(ridge, '_krr_pack_views')
    # RBFSampler gamma='scale': the capability half of the admission, at UNPACK
    assert 'km_scale_gamma_admit(route, 1)' in approx
