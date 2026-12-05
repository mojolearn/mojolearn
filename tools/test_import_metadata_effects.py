# SPDX-License-Identifier: Apache-2.0
"""Storage can be narrow; executing or publishing changed metadata cannot."""

import ast
import sys
from pathlib import Path
from textwrap import dedent

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane_select as ls
from import_metadata_effects import metadata_only_call

CALLER = """
from . import connector
class Model:
    def changed(self):
        return 1
FORMATS = {"format": {"Model": Model}}
CONTEXT = {}
connector.connect(CONTEXT, FORMATS)
"""


def proof(body, caller=CALLER, prefix=""):
    modules = {
        "bindings/mojolearn/caller.py": ast.parse(caller),
        "bindings/mojolearn/connector.py": ast.parse(
            prefix
            + "\ndef connect(context, formats):\n"
            + "\n".join("    " + line for line in dedent(body).splitlines())
        ),
    }
    call = modules["bindings/mojolearn/caller.py"].body[-1].value
    return metadata_only_call(
        "bindings/mojolearn/caller.py", call, {"FORMATS"}, modules.get, lambda *args: False
    )


def test_plain_class_registry_storage_has_no_model_execution():
    assert proof("""
        copied = {fmt: dict(classes) for fmt, classes in formats.items()}
        context['formats'] = copied
    """)


@pytest.mark.parametrize("index", [0, -1])
def test_literal_class_tuple_lookup_preserves_effect_tracking(index):
    prefix = "classes = (formats['format']['Model'],)\n"
    assert proof(prefix + f"context['class'] = classes[{index}]")
    assert not proof(prefix + f"classes[{index}].changed()")
    assert not proof(prefix + f"context['flag'] = len(classes[{index}].__dict__)")


@pytest.mark.parametrize("index", ["unknown_index", "2", "object()"])
def test_unproved_class_tuple_lookup_stays_wide(index):
    assert not proof("classes = (formats['format']['Model'],)\n"
                     + f"context['class'] = classes[{index}]")


@pytest.mark.parametrize(
    "body",
    [
        "for classes in formats.values():\n    for cls in classes.values():\n        cls.changed()",
        "unknown_callback(formats)",
        "for classes in formats.values():\n    for cls in classes.values():\n        context['flag'] = cls.custom_descriptor",
        "for classes in formats.values():\n    for cls in classes.values():\n        context['flag'] = len(cls.__dict__)",
        "for classes in formats.values():\n    for cls in classes.values():\n        context['flag'] = hasattr(cls, 'new_method')",
        "for classes in formats.values():\n    for cls in classes.values():\n        if len(cls.__dict__) > 2:\n            context['flag'] = True",
        "for classes in formats.values():\n    for cls in classes.values():\n        if len(cls.__dict__) > 2:\n            publish_flag(True)",
        "for classes in formats.values():\n    context['selected'] = tuple(name for name, cls in classes.items() if len(cls.__dict__) > 2)",
        "for classes in formats.values():\n    for cls in classes.values():\n        context['mixed'] = {'size': len(cls.__dict__), 'model': cls}",
        "for classes in formats.values():\n    for cls in classes.values():\n        context['flag'] = cls.__dict__['changed']",
        "return formats",
    ],
)
def test_calls_hooks_and_metadata_dependent_global_state_stay_wide(body):
    assert not proof(body)


def test_custom_metaclasses_are_not_builtin_class_metadata():
    caller = CALLER.replace("class Model:", "class Meta(type):\n    pass\nclass Model(metaclass=Meta):")
    assert not proof(
        "for classes in formats.values():\n    for cls in classes.values():\n        context['name'] = cls.__name__",
        caller,
    )


def test_registry_copy_does_not_assume_custom_keys_have_no_hash_hooks():
    caller = CALLER.replace('{"format": {"Model": Model}}', '{custom_key(): {"Model": Model}}')
    assert not proof("context['formats'] = {key: dict(classes) for key, classes in formats.items()}", caller)


def test_mapping_update_does_not_call_an_unknown_supplied_protocol():
    caller = CALLER.replace('{"format": {"Model": Model}}', "unknown_mapping()")
    assert not proof("context.update(formats)", caller)


@pytest.mark.parametrize(
    "prefix",
    [
        "def dict(values):\n    return unknown_callback(values)\n",
        "dict = unknown_callback\n",
        "dict = unknown_callback\ndict = another_callback\n",
    ],
)
def test_shadowed_builtins_do_not_acquire_storage_permission(prefix):
    assert not proof("context['formats'] = dict(formats)", prefix=prefix)


def test_rebound_callee_does_not_acquire_old_function_permission():
    caller = CALLER.replace(
        "connector.connect(CONTEXT, FORMATS)",
        "connector = unknown_provider()\nconnector.connect(CONTEXT, FORMATS)",
    )
    assert not proof("context['formats'] = dict(formats)", caller)


# lane_select._metadata_registry_guard proves _FORMATS keeps its literal contents only while the expansion doors'
# and scaler bridges' reviewed import hashes are current; since 2026-10-24 every one of them has moved, so the real
# guard keeps broad selection (safe) and any proof over the real connector would be vacuous. These tests check the
# connector analysis itself, as if the registry review were current: the stub keeps the guard's shape conditions.
def REVIEWED_GUARD(rel, name, mutators):
    return rel == "bindings/mojolearn/_host_common.py" and name == "_FORMATS" and len(mutators) == 1


def real_connector_call():
    # The archive connector's call and the `_FORMATS` registry are `_host_common.py`'s since lanes
    # host-glue-split-1 / host-glue-finish-1 (2026-11-28); `_classical_host.py` holds neither (lane py-tables-1).
    rel = "bindings/mojolearn/_host_common.py"
    calls = [
        node
        for node in ast.walk(ls._parse(rel))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "connect"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "_native_host_archive_bridge"
    ]
    assert len(calls) == 1
    return rel, calls[0]


def test_actual_archive_connector_publishes_class_derived_metadata_and_stays_wide():
    # b345355285 made the connector publish host_archive_fitted_estimators from callable(getattr(cls, "fit", None))
    # over the registry's classes: a class-derived value (like hasattr, refused above), so the real connector is
    # not metadata-only and lane_select keeps broad selection for _FORMATS edits, even with a current review.
    rel, call = real_connector_call()
    assert not metadata_only_call(
        rel, call, {"_FORMATS"}, ls._parse, ls._native_metadata_factory, REVIEWED_GUARD
    )
    assert not metadata_only_call(
        rel, call, {"_FORMATS"}, ls._parse, ls._native_metadata_factory, ls._metadata_registry_guard
    )


def test_try_blocks_are_analysed_on_every_path():
    # 8927e97ba6 put a try/except around an import-time probe in the archive connector
    assert proof("""
        try:
            mode = int(unknown_probe())
        except Exception:
            mode = -1
        context['formats'] = {fmt: dict(classes) for fmt, classes in formats.items()}
    """)
    for handler in ("    for classes in formats.values():\n        for cls in classes.values():\n            cls.changed()",
                    "    publish(formats)"):
        assert not proof("try:\n    mode = 1\nexcept Exception:\n" + handler)
        assert not proof("try:\n    mode = 1\nfinally:\n" + handler)
        assert not proof("try:\n" + handler + "\nexcept Exception:\n    pass")


def test_actual_tree_descriptor_installation_requires_a_proved_plain_class(monkeypatch):
    # The host archive connector gets this foreign class through a keyword
    # dictionary and tuple. Custom metaclasses can execute attribute writes.
    original = ls._parse
    rel, call = real_connector_call()
    path = "bindings/mojolearn/_forest_host.py"
    tree = ast.parse(ls._read(path))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "HostForest")
    cls.keywords.append(ast.keyword(arg="metaclass", value=ast.Name(id="UnknownMeta", ctx=ast.Load())))
    monkeypatch.setattr(ls, "_parse", lambda p: tree if p == path else original(p))
    assert not metadata_only_call(
        rel, call, {"_FORMATS"}, ls._parse, ls._native_metadata_factory, REVIEWED_GUARD
    )


@pytest.mark.parametrize(
    "extra",
    [
        "    for classes in formats.values():\n        for cls in classes.values():\n            cls.changed()\n",
        "    for classes in formats.values():\n        for cls in classes.values():\n            context['flag'] = len(cls.__dict__)\n",
        "    unknown_callback(formats)\n",
    ],
)
def test_actual_connector_perturbations_require_wide_selection(extra):
    rel, call = real_connector_call()
    bridge = "bindings/mojolearn/_native_host_archive_bridge.py"
    # Insert the perturbation into connect itself. Appending it to the file put
    # it in the last function: connect_peer since bfad7174b moved the peer link
    # there, where `formats` is not in scope and the connector never runs it.
    changed = ast.parse(ls._read(bridge))
    connect = next(node for node in changed.body if isinstance(node, ast.FunctionDef) and node.name == "connect")
    connect.body.extend(ast.parse(dedent(extra)).body)
    parse = lambda path: changed if path == bridge else ls._parse(path)
    assert not metadata_only_call(
        rel, call, {"_FORMATS"}, parse, ls._native_metadata_factory, REVIEWED_GUARD
    )


def test_class_layout_edits_do_not_enable_the_method_only_exception(monkeypatch):
    monkeypatch.setattr(ls, "_metadata_registry_guard", REVIEWED_GUARD)
    rel, call = real_connector_call()
    assert ls._import_time_hits(ast.Expr(value=call), {"_FORMATS"}, set(), set()) == "_FORMATS"
    # the real connector is not metadata-only (b345355285), so the method-only exception never applies to it
    assert ls._import_time_hits(ast.Expr(value=call), {"_FORMATS"}, set(), set(), rel=rel) == "_FORMATS"


def test_a_native_factory_that_executes_its_argument_is_not_storage(monkeypatch):
    real = ls._MojoDefGraph.text

    def changed(graph, node):
        text = real(graph, node)
        if node[-1] == "classical_attribute_descriptor_c":
            text = text.replace(
                "var descriptor = make_descriptor(function)",
                'make_descriptor = cpy.lib.get_function[PyObjectPtr]("PyObject_CallObject")\n'
                "        var descriptor = make_descriptor(function)",
            )
        return text

    monkeypatch.setattr(ls._MojoDefGraph, "text", changed)
    rel, call = real_connector_call()
    assert not metadata_only_call(
        rel, call, {"_FORMATS"}, ls._parse, ls._native_metadata_factory, REVIEWED_GUARD
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "FORMATS.update(unknown_mapping())",
        "unknown_callback(FORMATS)",
        "alias = FORMATS\nalias.update(unknown_mapping())",
    ],
)
def test_a_mutated_registry_is_not_proved_by_its_initial_literal(mutation):
    caller = CALLER.replace(
        "connector.connect(CONTEXT, FORMATS)", mutation + "\nconnector.connect(CONTEXT, FORMATS)"
    )
    assert not proof("context['formats'] = dict(formats)", caller)


@pytest.mark.parametrize(
    "mutation",
    ["provider", "getter", "imported_provider", "imported_getter", "local_installer", "imported_installer"],
)
def test_new_expansion_providers_and_module_hooks_invalidate_the_registry_proof(monkeypatch, mutation):
    original = ls._parse
    rel, call = real_connector_call()
    path = "bindings/mojolearn/_expansion_sequence.py"
    text = ls._read(path)
    if mutation == "provider":
        text += "\ndef classical_host_formats():\n    return unknown_mapping()\n"
    elif mutation == "imported_provider":
        text += "\nfrom .unknown import builder as classical_host_formats\n"
    elif mutation == "imported_getter":
        text += "\nfrom .unknown import lookup as __getattr__\n"
    elif mutation == "local_installer":
        text += (
            "\ndef install():\n    globals()['classical_host_formats'] = lambda: unknown_mapping()\n"
            "install()\n"
        )
    elif mutation == "imported_installer":
        text += "\nfrom .unknown import install\ninstall()\n"
    else:
        text = text.replace("def __getattr__(name):", "def __getattr__(name):\n    unknown_callback(name)")
    changed = ast.parse(text)
    monkeypatch.setattr(ls, "_parse", lambda p: changed if p == path else original(p))
    assert not metadata_only_call(
        rel, call, {"_FORMATS"}, ls._parse, ls._native_metadata_factory, REVIEWED_GUARD
    )


@pytest.mark.parametrize('bridge, signature', [
    ('_native_maxabs_bridge', 'def connect(scaler_class):'),
    ('_native_robust_bridge', 'def connect(scaler_class, qselect):'),
])
@pytest.mark.parametrize('extra', [
    '    unknown_installer()',
    '    scaler_class.fit(None)',
    "    globals()['dependent_flag'] = len(scaler_class.__dict__)",
])
def test_changing_an_existing_imported_connector_invalidates_import_review(monkeypatch, bridge, signature, extra):
    original = ls._parse
    rel, call = real_connector_call()
    path = 'bindings/mojolearn/' + bridge + '.py'
    source = ls._read(path)
    assert signature in source
    changed = ast.parse(source.replace(signature, signature + '\n' + extra))
    monkeypatch.setattr(ls, '_parse', lambda p: changed if p == path else original(p))
    assert not metadata_only_call(
        rel, call, {'_FORMATS'}, ls._parse, ls._native_metadata_factory, REVIEWED_GUARD
    )


def test_foreign_registry_attributes_do_not_taint_the_local_registry(monkeypatch):
    rel = "bindings/mojolearn/local.py"
    modules = {
        rel: ast.parse(
            "from . import foreign\n_FORMATS = {}\n"
            "def other():\n    return foreign._FORMATS\n"
            "def local():\n    return _FORMATS\n"
            "def unknown(obj):\n    return obj._FORMATS\n"
        ),
        "bindings/mojolearn/foreign.py": ast.parse("_FORMATS = {}\n"),
    }
    monkeypatch.setattr(ls, "_parse", modules.get)
    names, _ = ls._module_closure(rel, modules[rel], {"_FORMATS"}, runs=set())
    assert "local" in names and "unknown" in names
    assert "other" not in names


def test_import_alias_used_in_a_subscript_index_is_not_rebound(monkeypatch):
    from import_metadata_effects import Source

    rel = "bindings/mojolearn/local.py"
    tree = ast.parse(
        "def connect():\n    from . import foreign\n    rows = {}\n"
        "    rows[foreign.SUFFIX] = 1\n    return foreign._FORMATS\n"
    )
    foreign = ast.parse("SUFFIX = 'suffix'\n_FORMATS = {}\n")
    modules = {rel: tree, "bindings/mojolearn/foreign.py": foreign}
    source = Source(modules.get, lambda *args: False)
    target = source.target(rel, tree.body[0].body[-1].value, tree.body[0].body)
    assert target == ("bindings/mojolearn/foreign.py", foreign.body[-1].value)
