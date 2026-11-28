"""Every package file that reads a runtime owner's entry connects that owner first (lane host-owner-load-1).

Static: the package's source is parsed, nothing is imported and no shared library is loaded.

The rule (python/mojolearn/_host_import_aliases.py). `host_surface.HOST_IMPORT_ALIASES` lists, per runtime owner,
the entries it serves on the shared host owner. The owners of `HOST_IMPORT_ALIASES_AT_LOAD` are connected when the
shared host owner loads. Every other owner is connected by the glue of its own family, which calls
`connect_owners("<owner binding>")` at import before it reads an entry. A file that reads an entry without
connecting its owner would retain the native refusal, which raises by name on use.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "python" / "mojolearn"
HUB = "_mojolearn_tokenizer_host"
CONNECT_CALLS = ("connect_owners", "_connect_owners")

#: reader file -> the file that connects the owner for it: the reader passes the entry NAME to that file's
#: connection function, which connects the owner and then reads the entry by that name.
CONNECTED_THROUGH = {
    # the decomposition kit owners, one module each (lane py-algo-b3 split `_expansion_decomp.py`)
    "_decomp_dl.py": "_native_decomp_kit_bridge.py",
    "_decomp_pls.py": "_native_decomp_kit_bridge.py",
    "_decomp_mcd.py": "_native_decomp_kit_bridge.py",
    "_decomp_als.py": "_native_decomp_kit_bridge.py",
    "_decomp_linalg.py": "_native_decomp_kit_bridge.py",
}

#: Module attributes that hold the shared host owner after another module connected the owner: an entry read
#: through them (`_native_neural_bridge.RUNTIME.mamba_native_call`) is read at call time, after
#: models/causal_lm.py connected the neural owner and assigned the attribute (it is None until then).
RETAINED_RUNTIME = ("RUNTIME",)


def _literal(name):
    tree = ast.parse((PKG / "host_surface.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
    raise AssertionError(f"host_surface.{name} not found")


def _owner_of_entry():
    at_load = set(_literal("HOST_IMPORT_ALIASES_AT_LOAD").get(HUB, ()))
    out = {}
    for spec in _literal("HOST_IMPORT_ALIASES")[HUB]:
        if spec["binding"] in at_load:
            continue
        for name in tuple(spec["functions"]) + tuple(spec["types"]):
            assert name not in out, f"{name} is served by two owners"
            out[name] = spec["binding"]
    return out, at_load


def _package_files():
    return sorted(path for path in PKG.rglob("*.py")
                  if "tests" not in path.relative_to(PKG).parts and path.name != "host_surface.py")


def _connected(tree):
    """(owners a file connects by literal, calls with a non-literal argument)."""
    owners, opaque = set(), []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            if name in CONNECT_CALLS:
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        owners.add(arg.value)
                    else:
                        opaque.append(node.lineno)
    return owners, opaque


def _read_entries(tree, entries):
    """Entry names a file reads: `<x>.<entry>` (not through a retained runtime attribute) or the exact string."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in entries:
            through = node.value
            if isinstance(through, ast.Attribute) and through.attr in RETAINED_RUNTIME:
                continue
            out.setdefault(node.attr, node.lineno)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in entries:
            out.setdefault(node.value, node.lineno)
    return out


def test_every_reader_of_a_runtime_owner_entry_connects_that_owner():
    entries, _ = _owner_of_entry()
    trees = {path: ast.parse(path.read_text(encoding="utf-8")) for path in _package_files()}
    connected = {path.name: _connected(tree)[0] for path, tree in trees.items()}
    missing = []
    for path, tree in trees.items():
        if path.name == "_host_import_aliases.py":
            continue
        own = set(connected[path.name]) | set(connected.get(CONNECTED_THROUGH.get(path.name), ()))
        for name, line in sorted(_read_entries(tree, entries).items()):
            if entries[name] not in own:
                missing.append(f"{path.relative_to(ROOT)}:{line} reads {name} without connect_owners({entries[name]!r})")
    assert not missing, "\n".join(missing)


def test_connect_calls_name_real_owners_by_literal_and_every_owner_has_a_family():
    entries, at_load = _owner_of_entry()
    owners = {spec["binding"] for spec in _literal("HOST_IMPORT_ALIASES")[HUB]}
    assert at_load <= owners, at_load - owners
    named = set()
    for path in _package_files():
        if path.name == "_host_import_aliases.py":
            continue
        found, opaque = _connected(ast.parse(path.read_text(encoding="utf-8")))
        assert not opaque, f"{path.relative_to(ROOT)}:{opaque} connect_owners needs literal owner names (tools/lane_select.py reads them)"
        assert found <= owners, f"{path.relative_to(ROOT)} connects unknown owners {sorted(found - owners)}"
        named |= found
    assert named == owners - at_load, (sorted(owners - at_load - named), sorted(named & at_load))


def test_the_classical_doors_are_connected_together_where_their_context_keys_are_read():
    # A connection context is copied by the families that share it, so the seven doors of
    # `classical_native_call` are connected before the first context reads them, never one by one.
    tree = ast.parse((PKG / "_native_classical_bridge.py").read_text(encoding="utf-8"))
    doors = next(ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "_CLASSICAL_DOORS")
    entries, _ = _owner_of_entry()
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_classical_doors")
    assert _connected(function)[0] == {entries[name] for _, name in doors}
