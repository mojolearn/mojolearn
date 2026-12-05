"""Source contracts for manifold route migration; no runtime qualification."""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from boundary_keys_plain import plain  # noqa: E402


def _source(name):
    # Held keys and operation codes read back by name (lane bw2-manifold).
    return plain(name, (ROOT / name).read_text())


def test_route_connections_are_import_time_and_cover_both_families():
    tree = ast.parse(_source("python/mojolearn/_native_runtime_manifold_bridge.py"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "connect_bindings"]
    assert len(calls) == 1
    # `_mojolearn_umap`: UMAP's image, from the estimator's binding route.
    assert {ast.literal_eval(arg) for arg in calls[0].args} == {
        "_mojolearn_x_decomp", "_mojolearn_x_ann", "_mojolearn_decomp", "_mojolearn_umap"}


def _member_manifold_section():
    # The four x_decomp manifold estimators' public doors (Isomap, LocallyLinearEmbedding, MDS, ClassicalMDS):
    # since lane typed-core-L5 waves 4h-5 they are member doors in this provider (the old door's `_mani_arguments`,
    # `_lle_fit`, `_iso_fit`, `_mds_fit`, `_cmds_fit` and `mani_decomp_operation` are gone), from its
    # LocallyLinearEmbedding section to the end of the file.
    member = _source("providers/python/member_xdecomp_boundary_door.mojo")
    return member, member.split("# ------------------------------------------------------------ LocallyLinearEmbedding", 1)[1]


def test_native_manifold_selects_fitted_and_default_modes():
    source = _source("bindings/mani_decomp_native_door.mojo")
    # The selection (was `_mani_arguments` in the door above, audit lane A5 wave 5): `_mani_binding` picks the
    # estimator's image of the requested mode, `_mani_route` the default mode's (the LLE fit's helper image).
    member, manifold = _member_manifold_section()
    selection = member.split("def _mani_binding(", 1)[1].split("\ndef ", 1)[0]
    route = member.split("def _mani_route(", 1)[1].split("\ndef ", 1)[0]
    # The images are the estimator's own route (device= by the shared rule): one
    # held route per mode object, so device="cpu" beside a GPU set runs the CPU image.
    assert ('estimator_binding_routed(model, settings.mode, "_mojolearn_x_decomp", mani_route_context(context))'
            in selection)
    assert 'estimator_binding_routed(model, settings.default_mode, "_mojolearn_x_decomp", context)' in route
    # Every public operation of the four selects its images there (was: every operation through `_mani_arguments`).
    for door in ("def lle_public_fit(", "def lle_public_transform(", "def iso_public_fit(", "def _iso_public_held(",
                 "def cmds_public_fit(", "def mds_public_fit("):
        body = manifold.split(door, 1)[1].split("\ndef ", 1)[0]
        assert "_mani_binding(settings, args, model, context)" in body, door
    # the requested mode is the operation's captured settings mode (was `var requested = settings.mode`): the
    # routed call above passes `settings.mode` itself
    assert "settings.mode" in selection
    assert '.hasattr' not in source.split("def _mani_check(", 1)[1].split("def _mani_seed(", 1)[0]


def test_native_tsne_resolves_both_optional_binding_slots():
    source = _source("bindings/mani_tsne_native_unpack.mojo")
    # the routes are kept under the manifold entry's shared context (`mani_route_context`, lane typed-core-L5 wave 5:
    # the per-operation copy missed the route record on every call)
    assert ('estimator_binding_routed(model, settings.mode, "_mojolearn_x_ann", mani_route_context(context)) '
            'if args[0] is None else args[0]') in source
    assert ('estimator_binding_routed(model, settings.mode, "_mojolearn_decomp", mani_route_context(context)) '
            'if args[1] is None else args[1]') in source
    # The PCA start calls the typed decomposition entry table (core.decomp_entry_table_pca), not a
    # by-name optional entry of the estimators binding: the door resolves that entry from the estimators binding
    # into the TSNE member's route (`route.second`), and the member (x_ann/tsne_member.mojo, wave 5) calls it.
    assert 'var pca_key = decomp_pca_ops_key(estimators)' in source
    assert 'EntryRef(pca_ops_entry(pca_key),' in source
    member = _source("x_ann/tsne_member.mojo")
    assert 'pca_fit_owned_call(call[].route.second.call, call[].x.data,' in member


def test_manifold_kit_refuses_proxies_before_looking_up_cells():
    # lane entangled-mkit: the kit is typed RUN (bindings/mani_kit_run.mojo);
    # its UNPACK admits the exact module and connects the table provider once.
    source = _source("bindings/mani_kit_door.mojo")
    image = source.split("def mk_image(", 1)[1].split("\ndef ", 1)[0]
    assert 'raise Error("TypeError: manifold kit requires an exact native module")' in image
    assert image.index("raise Error") < image.index("kit_connect(")
    assert "object.__getattribute__" not in image
    assert ".getattr" not in image
    run = _source("bindings/mani_kit_run.mojo")
    assert "PythonObject" not in run and "std.python" not in run
    code = "\n".join(line.split("#", 1)[0] for line in run.splitlines())
    assert '"x_decomp_' not in code  # cell names appear only in comments naming the flag's origin


def test_manifold_input_copy_uses_snapshot_words_and_keeps_original_owner():
    # MDS's public fit (was the door's `_mds_fit`; the member door `mds_public_fit` since lane typed-core-L5 wave 4h):
    # its one init admission, the pin kept through the fit
    member, manifold = _member_manifold_section()
    mds = manifold.split("def mds_public_fit(", 1)[1].split("\ndef ", 1)[0]
    assert mds.count("admit_family_meta(") == 1
    assert "_ = init_pin^" in mds
    run = _source("bindings/mani_kit_run.mojo")
    copy = run.split("    def host_snapshot(", 1)[1].split("    def from_snapshot(", 1)[0]
    for forbidden in (".shape[", ".ndim", "classical_address("):
        assert forbidden not in copy
    assert "host_all_finite_f32(src, rows * cols)" in copy


def test_tsne_pca_and_optimizer_share_one_x_snapshot():
    source = _source("bindings/mani_tsne_native_unpack.mojo")
    entry = _source("bindings/manifold_native_pack.mojo")
    # One admission per call; the door's pin keeps X alive through every RUN step.
    assert entry.count('manifold_input(source, name, not tsne, context, x_pin)') == 1
    assert 'snapshot: ArrayMetadata' in source
    assert 'admit_family_meta(args[2]' not in source
    # The door hands the one snapshot's X address to the TSNE member (x_ann/tsne_member.mojo, lane typed-core-L5
    # wave 5), whose PCA start and optimizer both read that address (was: `_tsne_pca_start(estimators, x_address,
    # ...)` and `ann_tsne_fit_call(fit, x_address, y0_address, ...)` in the door).
    assert "call.x = MemberMatrix(x_address, n, d)" in source
    member = _source("x_ann/tsne_member.mojo")
    assert "_pca_start(slot, call, n, d, k, start)" in member
    assert "pca_fit_owned_call(call[].route.second.call, call[].x.data," in member
    assert "ann_tsne_fit_call(call[].route.entry.call, call[].x.data, start_address," in member  # typed call, same X address
    assert "x.shape" not in source
    assert "classical_address(x)" not in source
    assert "_ = snapshot" in source


def test_settings_admission_precedes_snapshot_and_is_shared_by_every_owner():
    source = _source("bindings/manifold_settings_native_door.mojo")
    assert source.index('self.fields = classical_family_admit(model)') < source.index('self.values = py_call(b.dict, self.fields)')
    assert source.count('context["backend_fields"]["_DEFAULT_MODE"]') == 1
    assert 'if manifold_fit_only(operation) or manifold_fit_transform(operation):' in source
    assert 'self.fitted = py_get(self.values, "numeric_mode_")' in source
    assert 'if operation != "family_mani_umap_transform":' in source
    assert '_setting(flat[i], context, depth + 1, freeze_buffers)' in source
    assert '_setting(value[keys[i]], context, depth + 1, freeze_buffers)' in source
    # Private byte copy of the configuration array, now through the CPython
    # buffer API instead of a bound tobytes call.
    assert 'native_array_from_bytes(String("B"), manifold_buffer_bytes(value))' in source
    assert '"PyBuffer_ToContiguous"' in _source("bindings/manifold_scalar_native_door.mojo")
    assert 'py_setitem(output, i, item)' in source
    # The private-buffer array is now snapshotted before it is returned (8c25f09b2c).
    assert ('var result = py_call(cls, shape, dtype=dtype, buffer=store)\n'
            '            _ = _snapshot(result, context)\n            return result') in source
    dispatch = _source("bindings/manifold_native_pack.mojo")
    assert dispatch.count('ManifoldSettings(model, operation, context)') == 1
    # The four x_decomp manifold estimators publish from their member doors (the manifold section of
    # providers/python/member_xdecomp_boundary_door.mojo, lane typed-core-L5 waves 4h-5); the old door keeps only
    # vendor_used / numeric_mode_used and the shared settings reads, so it publishes nothing but must still read no
    # estimator dictionary of its own.
    implementations = [(f"bindings/{owner}.mojo", _source(f"bindings/{owner}.mojo"))
                       for owner in ('mani_decomp_native_door', 'mani_tsne_native_unpack', 'mani_umap_native_door')]
    implementations.append(("providers/python/member_xdecomp_boundary_door.mojo (manifold section)",
                            _member_manifold_section()[1]))
    for owner, implementation in implementations:
        for forbidden in ('py_fields(model)', '_fields(model)', '_DEFAULT_MODE', 'family_raw_get(model', '_mani_mode('):
            assert forbidden not in implementation, (owner, forbidden)
        if owner == "bindings/mani_decomp_native_door.mojo":
            continue
        assert 'settings.values' in implementation, owner
        assert 'py_setitem(settings.fields,' in implementation, owner


def test_native_lifecycle_owns_checks_and_finished_results():
    entry = _source("bindings/manifold_native_pack.mojo")
    assert entry.index('manifold_require_fitted(') < entry.index('var x = manifold_input(')
    assert entry.index('manifold_ignored_target(') < entry.index('result = tsne_operation(')
    assert 'return manifold_finish(settings, result, method, names, context)' in entry
    source = _source("bindings/manifold_lifecycle_native_door.mojo")
    conversion = source.split('def _cast(', 1)[1].split('def _target_finite(', 1)[0]
    assert conversion.index('if not snapshot.castable:') < conversion.index('admitted_cast_f32(')
    assert 'snapshot.source.kind' not in source.split('def _target_finite(', 1)[1].split('def manifold_input(', 1)[0]
    assert 'parallel_public_result(result, method, PythonObject(None), context)' in source
    for forbidden in ('before_fit(', 'before_call(', '._mojolearn_after_fit(', '.warnings.warn('):
        assert forbidden not in source
