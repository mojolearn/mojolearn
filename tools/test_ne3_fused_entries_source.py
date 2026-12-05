"""Source contract of lane ne3-g-svc-gp-neighbors's auxiliary x_neighbors
operations and fused doors; source-only, no runtime claim."""
import re
from pathlib import Path
from boundary_keys_plain import plain  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NEW = [('ocsvm_labels', (4, 6, 5), 5, 'x_neighbors_ocsvm_labels', 4),
       # one more int each: the optional finite status address (lane a8b-device-x-neighbors-rest)
       ('nc_labels', (5, 5, 0), 6, 'x_neighbors_nc_labels', 5),
       ('nc_proba', (5, 5, 0), 7, 'x_neighbors_nc_proba', 5),
       ('lp_dense_proba', (5, 7, 2), 8, 'x_neighbors_lp_dense_proba', 6)]


def _read(path):
    return (ROOT / path).read_text()


def _extra():
    """The auxiliary operations in id order with their word counts, read from the hand-maintained
    tables (x_neighbors/descriptor_schema.mojo, descriptor_words.mojo; their generator was deleted
    2026-12-03): every id above XN_MODE_OPERATION."""
    schema = _read('x_neighbors/descriptor_schema.mojo')
    words = _read('x_neighbors/descriptor_words.mojo')
    mode = int(re.search(r'comptime XN_MODE_OPERATION = (\d+)', schema).group(1))
    ids = {int(i): n for n, i in re.findall(r'if name == "(\w+)":\n        return (\d+)\n', schema)}
    shapes = {int(i): (int(a), int(b), int(c)) for i, a, b, c in
              re.findall(r'if op == (\d+):\n        return \((\d+), (\d+), (\d+)\)\n', words)}
    return [(ids[i], shapes[i]) for i in sorted(ids) if i > mode]


def test_extra_operations_are_appended_and_generated():
    EXTRA = _extra()
    names = [name for name, _ in EXTRA]
    assert names[:5] == ['ocsvm_alpha_init', 'unit_ff', 'ocsvm_resident', 'capabilities', 'pcs_draw']
    for name, counts, aux, _, _ in NEW:
        assert (name, counts) in EXTRA
        assert names.index(name) == aux
    schema = _read('x_neighbors/descriptor_schema.mojo')
    # The count follows the packed table (lane dead-ops, 2026-12-02: derived, it had gone stale at 90).
    packed = int(re.search(r'comptime XN_MODE_OPERATION = (\d+)', schema).group(1))
    assert f'comptime XN_OPERATION_COUNT = {packed + 1 + len(EXTRA)}' in schema
    # The auxiliary ids follow the packed table and the mode operation, so they
    # move when a packed op is removed (457fe9f524 dropped group_mean).
    first_aux = int(re.search(r'comptime XN_MODE_OPERATION = (\d+)', schema).group(1)) + 1
    for name, counts, aux, _, _ in NEW:
        assert f'if name == "{name}":\n        return {first_aux + aux}\n' in schema


def test_aux_operations_exist_on_both_targets_with_capability_bits():
    for target in ('device', 'host'):
        aux = _read(f'x_neighbors/native_descriptor_aux_{target}.mojo')
        for name, _, op, _, bit in NEW:
            assert re.search(rf'\bop == {op}\b', aux), (target, name)
        assert '<< 4)' in aux and '<< 5)' in aux and '<< 6)' in aux


def test_exports_registered_on_both_bindings_and_listed():
    surface = _read('python/mojolearn/_surface_neighbors.py')
    execute = _read('providers/python/x_neighbors_descriptor_pyapi_door.mojo')
    for suffix in ('', '_host'):
        binding = _read(f'bindings/_mojolearn_x_neighbors{suffix}.mojo')
        for name, _, _, export, _ in NEW:
            assert f'("{export}")' in binding, (suffix, export)
    for name, _, _, export, _ in NEW:
        assert f'"{export}"' in surface
        assert f'name == "{name}"' in execute


def test_fused_doors_keep_the_op_chain_fallback():
    ocsvm = _read('bindings/svc_ocsvm_boundary_unpack.mojo')
    # The fused labels route is taken only when the entry exists; otherwise the kernel-product
    # chain runs (typed driver calls since the door moved off named xn_* lookups): UNPACK picks
    # the path, the typed RUN executes it.
    product = ocsvm.index('request.path = OC_QUERY_KERNEL_PRODUCT')
    assert product < ocsvm.index('if labels and _ocsvm_labels_available(binding):', product)
    run = _read('svm/svc_ocsvm_native_run.mojo')
    assert run.index('if r.path == OC_QUERY_FUSED_LABELS:') < run.index('oc_kernel_product(driver,')
    local = _read('neighbors/nearest_centroid_run.mojo')
    # NearestCentroid: the fused label kernel when the connection has it, the distance/score
    # label chain otherwise (the typed RUN on the connected driver; the door only UNPACKs).
    assert 'var fused = nc_fused(request.fused, request.rows)' in local
    run = local.split('def nc_labels_run(', 1)[1].split('\ndef ', 1)[0]
    assert run.index('if fused:') < run.index('plan.distance_labels(driver, dst, request.euclidean)')
    assert run.rindex('if fused:') < run.index('plan.score_labels(driver, dst)')
    # LabelPropagation: the fused query when the image carries it, the operation chain otherwise
    # (typed RUN, neighbors/label_propagation_run.mojo). The query's one UNPACK picks it
    # (cbf7d7d06e moved the image check into bindings/neighbors_lp_query_unpack.mojo `lp_query_unpack`).
    unpack = _read('bindings/neighbors_lp_query_unpack.mojo')
    assert 'var fused = not knn and lp_dense_available(binding)' in unpack
    # Wave 5 (lane typed-core-L4): the public query runs in the XNEIGHBORS member. The adapter's UNPACK
    # reads the image's dense-proba operation into the state's word [12] (fit and the hold's import),
    # and the member's query request carries it to the same typed RUN on the connected entry.
    adapter = _read('providers/python/xneighbors_public_door.mojo')
    assert adapter.count('var dense = (not knn) and lp_dense_available(binding)') == 2
    member = _read('core/xneighbors_member.mojo')
    assert 'slot[].lp_fused = words[12] != 0.0' in member
    assert 'var fused = (not knn) and slot[].lp_fused' in member
    assert member.count('lp_query_run(XnDriver(call[].route.entry.call), request)') == 2
    chain = _read('neighbors/label_propagation_run.mojo')
    assert 'if lp_query_fused(request):' in chain and 'xn_semi_row_normalize_request(' in chain
    cluster = _read('bindings/mcls_cluster_door.mojo')
    # homogeneity_completeness_v_measure: one union encode and ONE call of the image's fused body,
    # through the cluster table's typed RUN (lane mf-cluster5, core/metrics_cluster_table.mojo).
    assert 'cluster_hcv_run(entry, t, p, n, beta)' in cluster
    table = _read('core/metrics_cluster_table.mojo')
    assert 'CLUSTER_OP_HCV, base, base + 4 * n' in table
    for path in ('metrics/cluster_entry_device.mojo', 'metrics/host/cluster_entry_host.mojo'):
        assert 'if operation == CLUSTER_OP_HCV:' in _read(path), path
    for path in ('bindings/_mojolearn_metrics.mojo', 'bindings/_mojolearn_metrics_host.mojo'):
        assert '("homogeneity_completeness_v_measure")' in _read(path)


def test_v_measure_has_one_composer():
    for path in ('metrics/impl/stats/detail/v_measure.mojo', 'metrics/host/metrics_oracle.mojo',
                 'metrics/estimator.mojo', 'metrics/mojolearn_metrics_host_run.mojo'):  # host RUN moved, 80710606b8
        text = _read(path)
        assert 'v_measure_from' in text, path
        assert '(1.0 + beta) *' not in text, path


def test_svc_score_compares_codes():
    # The door switches on leaf codes (lane bw2-svm): read its by-name form.
    svc = plain('bindings/svc_kernel_native_door.mojo', _read('bindings/svc_kernel_native_door.mojo'))
    body = svc[svc.index('if operation == "family_svc_svc_score":'):]
    body = body[:body.index('if operation == "family_svc_svr_predict":')]
    assert 'SVC_QUERY_CODES' in body and 'svc_decode' not in body


def test_host_lp_resident_loop_runs_the_door_ops():
    host = _read('x_neighbors/iter_host.mojo')
    start = host.index('def op_lp_iterate_knn(')
    loop = host[start:host.index('\n\n\n', start)]
    assert '_host_absdiff_sum(' in loop and 'op_lp_knn_product(' in loop
    assert '_host_lp_clamp(' in loop and '_host_ls_clamp(' in loop
    assert 'absdiff_sum_item(' not in loop
    assert 'def lp_fast_resident(' not in host
