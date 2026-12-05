"""The runtime's host route table agrees with the manifest it is generated from (lane host-surface-1, 2026-11-28).

Static: the manifest is loaded by path (it imports nothing from the package), the table is parsed, nothing is built.
"""
import ast
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "bindings" / "mojolearn"


def _generator():
    spec = importlib.util.spec_from_file_location("test_host_routes_table_gen", ROOT / "tools" / "host_routes_table.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_table_is_the_manifests():
    gen = _generator()
    text = (PKG / gen.OUT_NAME).read_text(encoding="utf-8")
    assert gen.problems(text, gen.derive(gen.load_manifest())) == []


def test_the_rendered_table_checks_clean_and_a_changed_value_does_not():
    gen = _generator()
    values = gen.derive(gen.load_manifest())
    text = gen.render(values)
    assert gen.problems(text, values) == []
    stale = dict(values, ROUTED_MODULES=dict(values["ROUTED_MODULES"], _mojolearn_extra="_mojolearn_extra_host"))
    assert any("ROUTED_MODULES" in line for line in gen.problems(text, stale))
    reordered = dict(values, EXPANSION_LANES=tuple(reversed(values["EXPANSION_LANES"])))
    assert any("EXPANSION_LANES" in line for line in gen.problems(text, reordered))
    assert any("binds X" in line for line in gen.problems(text + "\nX = 1\n", values))
    assert any("functions differ" in line for line in gen.problems(text + "\ndef extra():\n    pass\n", values))


def test_the_package_import_reads_the_table_not_the_manifest():
    # `import mojolearn` runs _backend, _host_import_aliases and _device_table at import; none of them imports
    # host_surface any more (the verify, gate and tool modules still do, explicitly).
    for name in ("_backend.py", "_host_import_aliases.py", "_device_table.py"):
        tree = ast.parse((PKG / name).read_text(encoding="utf-8"))
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level == 1
                    for alias in node.names}
        assert "host_surface" not in imported, name
        assert "_host_routes" in imported, name
