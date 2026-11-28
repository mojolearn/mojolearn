"""Every package file that reads a runtime owner's entry connects that owner first (lane host-owner-load-1).

Static: the package's source is parsed, nothing is imported and no shared library is loaded.

The rule (python/mojolearn/_host_import_aliases.py). `host_surface.HOST_IMPORT_ALIASES` lists, per runtime owner,
the entries it serves on the shared host owner. The owners of `HOST_IMPORT_ALIASES_AT_LOAD` are connected when the
shared host owner loads. Every other owner is connected by the glue of its own family, which calls
`connect_owners("<owner binding>")` at import before it reads an entry. A file that reads an entry without
connecting its owner would retain the native refusal, which raises by name on use.
"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "python" / "mojolearn"
HUB = "_mojolearn_tokenizer_host"
CONNECT_CALLS = ("connect_owners", "_connect_owners")
sys.path.insert(0, str(ROOT / "tools"))
import door_routes  # noqa: E402  the native door-set table, executed from its Mojo source

#: The door connection (lane family-door-1, 2026-11-28): `connect_doors("<glue family>")` and
#: `_native_family_bridge.connect("<glue family>")` connect the owners behind the family's doors
#: (bindings/native_operation_codes.mojo `classical_glue_doors`); these two files forward their
#: callers' names (non-literal) and the connector holds the door table `_DOOR_ENTRIES`.
DOOR_CONNECTOR = "_native_classical_bridge.py"
FORWARDERS = (DOOR_CONNECTOR, "_native_family_bridge.py")


def _raw(path):
    target = ROOT / path
    return target.read_text(encoding="utf-8") if target.is_file() else None


def _module_literal(path, name):
    tree = ast.parse((PKG / path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value), node.value
    raise AssertionError(f"{path}: {name} not found")


def _door_families(tree):
    """(glue families a file names at a door connection, lines of non-literal ones)."""
    families, opaque = set(), []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "attr", None) or getattr(func, "id", None)
        bridge = (isinstance(func, ast.Attribute) and func.attr == "connect" and isinstance(func.value, ast.Name)
                  and func.value.id == "_native_family_bridge")
        if name != "connect_doors" and not bridge:
            continue
        if node.keywords or not all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in node.args):
            opaque.append(node.lineno)
            continue
        named = {a.value for a in node.args}
        if bridge and not named:
            named = set(_module_literal("_native_family_bridge.py", "_DEFAULT_DOORS")[0])
        families |= named
    return families, opaque


def _door_owners(families):
    entries = _module_literal(DOOR_CONNECTOR, "_DOOR_ENTRIES")[0]
    owner_of, _ = _owner_of_entry()
    out = set()
    for family in families:
        doors = door_routes.glue_doors(_raw, family)
        assert doors is not None, f"{family!r} is not a glue family of bindings/native_operation_codes.mojo"
        out |= {owner_of[entries[door]] for door in doors if entries[door] in owner_of}
    return out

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


#: The manifest and its generated runtime copy (tools/host_routes_table.py) list every owner's entries as data.
_TABLE_FILES = ("host_surface.py", "_host_routes.py")


def _package_files():
    return sorted(path for path in PKG.rglob("*.py")
                  if "tests" not in path.relative_to(PKG).parts and path.name not in _TABLE_FILES)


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
    """Entry names a file reads: `<x>.<entry>` (not through a retained runtime attribute) or the exact string.
    The connector's door table (`_DOOR_ENTRIES`) is data its callers' families select from, not a read."""
    out = {}
    table = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "_DOOR_ENTRIES":
            table = {id(n) for n in ast.walk(node.value)}
    for node in ast.walk(tree):
        if id(node) in table:
            continue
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
    connected = {path.name: _connected(tree)[0] | _door_owners(_door_families(tree)[0])
                 for path, tree in trees.items()}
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
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found, opaque = _connected(tree)
        families, door_opaque = _door_families(tree)
        if path.name in FORWARDERS:
            opaque, door_opaque = [], []      # they forward the names their callers spell
        assert not opaque, f"{path.relative_to(ROOT)}:{opaque} connect_owners needs literal owner names (tools/lane_select.py reads them)"
        assert not door_opaque, f"{path.relative_to(ROOT)}:{door_opaque} a door connection needs literal glue families (tools/lane_select.py reads them)"
        found = found | _door_owners(families)
        assert found <= owners, f"{path.relative_to(ROOT)} connects unknown owners {sorted(found - owners)}"
        named |= found
    assert named == owners - at_load, (sorted(owners - at_load - named), sorted(named & at_load))


def test_the_door_table_is_in_the_native_door_order_and_every_family_has_a_set():
    # The connector's `_DOOR_ENTRIES[d]` is the export the native door `d` runs: the literal of its
    # `classical_door_call` in bindings/classical_native_pack.mojo, under the `OP_DOOR_*` /
    # `CLASSICAL_DOOR_*` word with that number (lane family-door-1, 2026-11-28).
    model = door_routes.Model(_raw)
    entries = _module_literal(DOOR_CONNECTOR, "_DOOR_ENTRIES")[0]
    assert len(entries) == model.ns["OP_DOOR_COUNT"]
    pack = (ROOT / "bindings" / "classical_native_pack.mojo").read_text(encoding="utf-8")
    pairs = re.findall(r"door == ((?:OP|CLASSICAL)_DOOR_[A-Z]+):\n\s+return classical_door_call\([^\n]*\"(\w+)\", args_ptr\)",
                       pack)
    assert len({word for word, _ in pairs}) >= 6, pairs
    for word, entry in pairs:
        assert entries[model.ns[word]] == entry, (word, entry)
    owner_of, _ = _owner_of_entry()
    assert all(name in owner_of for name in entries), [n for n in entries if n not in owner_of]
    for index in range(model.ns["CLASSICAL_GLUE_FAMILIES"]):
        family = model.ns["classical_glue_family"](index)
        assert door_routes.glue_doors(_raw, family), family
    assert door_routes.glue_doors(_raw, "not a family") is None


def test_no_glue_file_of_a_plain_linear_prep_or_decomposition_estimator_connects_the_family_doors():
    # Acceptance of lane family-door-1: the trees, kernel, metrics and linalg doors are connected only by
    # the glue that passes their operations.
    plain = {"linear_model.py", "preprocessing.py", "decomposition.py", "_classical_owner.py",
             "_native_classical_bridge.py", "_native_family_bridge.py"}
    heavy = _door_owners({"kernel", "metrics", "linalg"}) | {"_mojolearn_runtime_trees_host"}
    for name in sorted(plain):
        path = PKG / name
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        got = (_connected(tree)[0] | _door_owners(_door_families(tree)[0])) & heavy
        assert not got, (name, sorted(got))
