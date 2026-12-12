"""SVC native settings/dispatch source contracts; no compiled-runtime claim.

The checks of the old package's kernel SVM doors (their UNPACK / PACK files and the member boundary door) went
with those doors; the RUN side (the member, the fit / query runs, the transport and the dispatch tables) stays
checked here.
"""
from pathlib import Path
import re
from check_generation_native_boundary import missing_sources  # src/ and the repository root, as the build

ROOT = Path(__file__).resolve().parents[1]
MEMBER = (ROOT / 'src/svm/kernel_svm_member.mojo').read_text()
RUN = (ROOT / 'src/svm/svc_kernel_native_run.mojo').read_text()
FIT = (ROOT / 'src/svm/svc_kernel_fit_run.mojo').read_text()
TRANSPORT = (ROOT / 'src/svm/svc_native_api.mojo').read_text()
DEVICE = (ROOT / 'src/svm/svc_native_device.mojo').read_text()
NATIVE = (ROOT / 'src/svm/native_descriptor_dispatch.mojo').read_text()
SETTINGS = (ROOT / 'src/svm/operation_metadata.mojo').read_text()


def body(name, text):
    return re.search(rf'^def {name}\(.*?(?=^def |^struct |\Z)', text, re.M | re.S).group()


def test_native_settings_and_numerical_dispatch_have_no_provider_backedge():
    _, errors = missing_sources(('svm.operation_metadata', 'svm.native_descriptor_dispatch'))
    assert not errors, errors
    for forbidden in ('PythonObject', 'py_call', 'family_call', 'providers.python'):
        assert forbidden not in NATIVE and forbidden not in SETTINGS


def test_repeated_binary_calls_do_not_reread_model_settings_or_query_shape():
    # RUN is typed and holds no Python object: a solve or a machine cannot re-read a model field, a
    # provider or the query's shape.
    for text in (RUN, FIT, TRANSPORT, DEVICE, MEMBER):
        for forbidden in ('PythonObject', 'std.python', 'svc_field(', 'py_call', 'family_call'):
            assert forbidden not in text


def test_original_numerical_owners_and_output_layout_are_preserved():
    assert 'svc_fit_host_borrowed(Int(xp), QueryFold.none(), y, n, d,' in NATIVE
    assert 'svc_predict_host(x, n, d, support, dual, count,' in NATIVE
    assert 'if p[3] != 4:' in NATIVE  # precomputed does not read support rows
    for slot, field in enumerate(('b', 'n_support', 'n_iter', 'label0', 'label1')):
        assert f'info[{slot}] = Float64(result.{field})' in NATIVE
    assert 'bounds = read_f32(a[6], n)' in NATIVE
    assert 'native_descriptor_report(problem, context, sink)' in NATIVE


def test_all_solve_and_machine_call_sites_receive_operation_snapshot():
    # Every solve and every machine query takes the operation's settings record (SvcOperationSettings):
    # the binary solve, the pair solves and the fold solves; the inference machines and Platt's held rows.
    assert FIT.count('_solve(drivers, settings,') == 2  # one-vs-one, Platt
    assert FIT.count('drivers.fit(SvcFitRequest(') == 2  # _solve (short form) and the binary machine
    assert FIT.count('drivers.query(SvcQueryRequest(') == 1 and RUN.count('drivers.query(SvcQueryRequest(') == 1
    for name in ('_fit_ovo', '_platt'):
        assert 'settings: SvcOperationSettings' in body(name, FIT).split('raises', 1)[0]


def test_pair_fold_and_calibration_calls_use_same_native_provider():
    # Every pair, fold, calibration and epilogue launch goes through the one typed driver record
    # (core/svc_native_api.mojo SvcDrivers).
    for function in ('svc_bounds_run', '_gather', '_fit_ovo', '_platt'):
        src = body(function, FIT)
        assert 'drivers: SvcDrivers' in src.split('raises', 1)[0]
    assert 'drivers.epilogue(SVC_GLUE_SELECT,' in body('_fit_ovo', FIT) and 'drivers.epilogue(SVC_GLUE_SELECT,' in body('_platt', FIT)
    assert 'drivers.epilogue(SVC_GLUE_FOLD,' in body('_platt', FIT) and 'drivers.epilogue(SVC_GLUE_FOLD_FINISH,' in body('_platt', FIT)
    assert 'drivers.splitmix(' in body('_platt', FIT) and 'drivers.platt(' in body('_platt', FIT)
    assert 'drivers.epilogue(SVC_GLUE_C_ROWS,' in body('svc_bounds_run', FIT)
    assert RUN.count('drivers.epilogue(') == 3  # the cross-kernel column gather (SVC machines, SVR) and the per-row epilogue


def test_epilogue_typed_bridge_retains_numerical_owners():
    new = (ROOT / 'src/svm/native_epilogue_dispatch.mojo').read_text()
    numerical = r'\b(?:device_gather|device_select|device_fold_split|device_fold_finish|device_c_rows|device_pair_epilogue|device_platt_train|device_splitmix_perm)\('
    assert re.findall(numerical, new)
    assert 'Python' not in new and 'py=' not in new
    abi = re.search(r'^def svc_binary_v1\(.*?(?=^struct )', NATIVE, re.M | re.S).group()
    assert abi.index('svc_binary_spans(op, na, np, nf)') < abi.index('native_descriptor_words(aa, na)')
    schema=(ROOT/'src/svm/native_descriptor_schema.mojo').read_text()
    assert 'na != expected_a or np != expected_p or nf != expected_f' in schema
    for message in ('svc gather: an identity axis must keep its length', 'svc fold: bad fold range',
                    'svc_pair_epilogue: needs a pair and two classes', 'svc_splitmix_perm: n exceeds int32'):
        assert message in new


def test_svr_uses_same_provider_and_retains_native_solver():
    source = (ROOT / 'src/svm/native_svr_dispatch.mojo').read_text()
    assert 'Python' not in source and 'py=' not in source
    assert 'svr_fit_host_borrowed(' in source and 'svr_predict_host(' in source
    assert 'if kernel != 4:' in source
    # The member fits and queries through the route's SVR table.
    assert 'SvrNativeDriver(route.third.call).fit(request)' in body('_fit_svr', MEMBER)
    assert 'SvrNativeDriver(route.third.call).query(request, resident)' in body('_predict', MEMBER)
    assert 'ip.unsafe_store(2, Float64(res.n_iter))' in source
    assert 'if len(params) != 9 and len(params) != 10 and len(params) != 12:' in source
    assert 'if len(params) != 7 and len(params) != 9:' in source


def test_svc_auxiliary_dispatch_retains_native_owners_and_operation_metadata():
    aux=(ROOT/'src/svm/native_auxiliary_dispatch.mojo').read_text()
    for name in ('scale_gamma_limbs_device','ovo_layout_device','ovo_dual_gemv_device','ovo_check_result'):
        assert name+'(' in aux
    assert 'drivers.scale_gamma_limbs(' in body('svc_gamma_run', FIT) and 'scale_gamma_from_limbs(limbs, cells, cols)' in body('svc_gamma_run', FIT)
    for name, code in (('FLAGS', 8), ('SCALE_GAMMA', 9), ('OVO', 10)):
        assert f'SVC_TABLE_{name} = {code}' in TRANSPORT
    # coef_ runs in the member (`_coef_into`, the one body of the public coef_ query and MEMBER_BLOCK_COEF).
    assert 'svc_coef_run(_drivers(call),' in body('_coef_into', MEMBER) and RUN.count('drivers.dual_gemv(') == 1
    assert 'SVC_TABLE_GEMV = 11' in TRANSPORT
    assert 'drivers.ovo_layout(addresses, words)' in body('_fit_ovo', FIT)
    assert not (ROOT/'providers/python/svc_descriptor_pyapi_door.mojo').exists()
    assert 'native_descriptor_call_fixed(self.table, SVC_TABLE_EPILOGUE, a, p, f)' in TRANSPORT


def test_svm_shared_inputs_are_snapshotted_outside_pair_and_fold_loops():
    # X's address, rows, columns and cell count enter the plan once (SvcFitPlan); the pair and fold loops read the plan.
    for field in ('plan.x = src.x', 'plan.rows = rows', 'plan.cols = cols', 'plan.cells = rows * cols'):
        assert body('_fit_svc', MEMBER).count(field) == 1, field
    for name in ('_fit_ovo', '_platt'):
        assert 'plan: SvcFitPlan' in body(name, FIT).split('raises', 1)[0]


def test_cpu_svm_table_uses_same_schema_and_existing_host_owners():
    host=(ROOT/'src/svm/host/native_descriptor_dispatch.mojo').read_text()
    assert 'String(SVC_ABI_NAME)' in host
    assert 'svc_binary_spans(op, na, np, nf)' in host
    assert host.index('svc_binary_spans(op, na, np, nf)') < host.index('native_descriptor_words(aa, na)')
    for name in ('svc_fit_host','svc_predict_host','svr_fit_host','svr_predict_host'):
        assert name+'(' in host
    assert 'svm.estimator' not in host
    native=(ROOT/'src/svm/host/native_epilogue_dispatch.mojo').read_text()
    calls=r'\bhost_(?:gather|select|fold_split|fold_finish|c_rows|check_pairs|pair_epilogue|platt_train|splitmix_perm)\('
    assert re.findall(calls,native)
    assert 'dec_addr if nsr * nsc > 0 else dst' in native
    assert 'pairs_addr if mode != EPI_BINARY_CODES else dst' in native
    _,errors=missing_sources(('svm.host.native_descriptor_dispatch',))
    assert not errors,errors
